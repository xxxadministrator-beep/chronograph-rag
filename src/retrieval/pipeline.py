from __future__ import annotations

from dataclasses import dataclass
import re
import time
from typing import Dict, List, Optional, Set, Tuple

from src.indexing.hash_store import MetadataAndGraphStore
from src.indexing.hybrid_store import HybridIndexManager
from src.models.embedder import BaseEmbedder
from src.models.llm import LLMClient
from src.models.reranker import BaseReranker
from src.models.schema import (
    ChildChunk,
    CitationItem,
    QueryResponse,
    RetrievalCandidate,
    TraceStep,
)
from src.retrieval.cache import LayeredCacheManager
from src.retrieval.conflict import TemporalConflictEngine

CITATION_TAG_RE = re.compile(r"\[(chunk_[a-f0-9]{8,12})\]")


@dataclass
class PipelineOverrides:
    """Pluggable feature switches for interactive X-Ray testing and quantitative Ablation Studies."""
    enable_hybrid_bm25: Optional[bool] = None
    enable_parent_child: bool = True
    enable_graph_expansion: Optional[bool] = None
    enable_rerank: Optional[bool] = None
    enable_temporal_decay: Optional[bool] = None
    enable_crag_fallback: Optional[bool] = None
    use_cache: bool = True
    skip_llm_generation: bool = False
    top_k: Optional[int] = None


class ChronoGraphPipeline:
    """
    End-to-End Online Adaptive RAG Pipeline:
      1. Intent Router & Two-Tier Cache Lookup (Exact Hash + Semantic Vector >= 0.965).
      2. Multi-Channel Recall: Dense (BGE-M3) + Sparse (BM25) + 1-Hop Bidirectional [[WikiLink]] Graph Expansion.
      3. Weighted Reciprocal Rank Fusion (RRF).
      4. Cross-Encoder Neural Reranking (ONNX BGE-Reranker-Base) + Temporal Decay Calibration.
      5. CRAG Low-Confidence Secondary Retrieval (Query Rewrite + Expanded Recall) & Unanswerable Refusal Guard.
      6. Cross-Period Version Conflict Detection + Parent-Chunk Context Restoration + [Chunk_ID] Citation Audit.
    """

    def __init__(
        self,
        cfg: dict,
        embedder: BaseEmbedder,
        reranker: BaseReranker,
        llm: LLMClient,
        meta_store: MetadataAndGraphStore,
        index_manager: HybridIndexManager,
        cache_manager: LayeredCacheManager,
    ) -> None:
        self.cfg = cfg
        self.embedder = embedder
        self.reranker = reranker
        self.llm = llm
        self.meta_store = meta_store
        self.index_manager = index_manager
        self.cache_manager = cache_manager

        r_cfg = cfg["retrieval"]
        self.dense_top_k = int(r_cfg.get("dense_top_k", 12))
        self.bm25_top_k = int(r_cfg.get("bm25_top_k", 12))
        self.default_hybrid_bm25 = bool(r_cfg.get("enable_hybrid_bm25", True))
        self.default_graph_exp = bool(r_cfg.get("enable_graph_expansion", True))
        self.graph_seed_top_n = int(r_cfg.get("graph_seed_top_n", 4))
        self.graph_max_neighbors = int(r_cfg.get("graph_max_neighbors", 6))
        self.rrf_k = int(r_cfg.get("rrf_k", 60))
        self.rrf_weights = r_cfg.get("rrf_weights", {"dense": 1.0, "bm25": 0.85, "graph": 0.75})
        self.default_rerank = bool(r_cfg.get("enable_rerank", True))
        self.default_top_k = int(r_cfg.get("rerank_top_k", 5))
        self.default_temporal = bool(r_cfg.get("enable_temporal_decay", True))
        self.default_crag = bool(r_cfg.get("enable_crag_fallback", True))
        self.low_conf_threshold = float(r_cfg.get("low_confidence_threshold", 0.36))
        self.refusal_threshold = float(r_cfg.get("refusal_threshold", 0.18))

        self.conflict_engine = TemporalConflictEngine(
            alpha=float(r_cfg.get("temporal_alpha", 0.16)),
            half_life_days=float(r_cfg.get("temporal_half_life_days", 240.0)),
        )

    def _resolve_flags(self, ov: PipelineOverrides) -> Dict[str, any]:
        return {
            "bm25": self.default_hybrid_bm25 if ov.enable_hybrid_bm25 is None else ov.enable_hybrid_bm25,
            "parent_child": ov.enable_parent_child,
            "graph": self.default_graph_exp if ov.enable_graph_expansion is None else ov.enable_graph_expansion,
            "rerank": self.default_rerank if ov.enable_rerank is None else ov.enable_rerank,
            "temporal": self.default_temporal if ov.enable_temporal_decay is None else ov.enable_temporal_decay,
            "crag": self.default_crag if ov.enable_crag_fallback is None else ov.enable_crag_fallback,
            "top_k": ov.top_k or self.default_top_k,
        }

    @staticmethod
    def _flags_signature(flags: Dict[str, any], skip_llm: bool) -> str:
        return (
            f"b={int(flags['bm25'])}|pc={int(flags['parent_child'])}|g={int(flags['graph'])}|"
            f"r={int(flags['rerank'])}|t={int(flags['temporal'])}|c={int(flags['crag'])}|"
            f"k={flags['top_k']}|nollm={int(skip_llm)}"
        )

    def _retrieve_and_rank_once(
        self,
        search_query: str,
        query_vec: List[float],
        flags: Dict[str, any],
        trace: List[TraceStep],
        recall_multiplier: int = 1,
        stage_prefix: str = "",
        rerank_query: Optional[str] = None,
    ) -> List[RetrievalCandidate]:
        t_rec = time.perf_counter()
        d_k = self.dense_top_k * recall_multiplier
        b_k = self.bm25_top_k * recall_multiplier

        # 1. Dense Recall
        dense_hits = self.index_manager.search_dense(query_vec, top_k=d_k)

        # 2. Sparse BM25 Recall
        bm25_hits: List[Tuple[str, float]] = []
        if flags["bm25"]:
            bm25_hits = self.index_manager.search_bm25(search_query, top_k=b_k)

        # Collect candidate records & seed doc_ids for 1-Hop WikiLink Graph Expansion
        cand_map: Dict[str, RetrievalCandidate] = {}
        seed_docs_ordered: List[str] = []

        def _ensure_cand(cid: str) -> Optional[RetrievalCandidate]:
            if cid in cand_map:
                return cand_map[cid]
            child: Optional[ChildChunk] = self.meta_store.get_child_by_id(cid)
            if not child:
                return None
            parent_text = child.content
            if flags["parent_child"]:
                parent_obj = self.meta_store.get_parent_by_id(child.parent_id)
                if parent_obj:
                    parent_text = parent_obj.content
            rc = RetrievalCandidate(
                chunk_id=child.chunk_id,
                parent_id=child.parent_id,
                doc_id=child.doc_id,
                doc_title=child.doc_title,
                header_path=child.header_path,
                modality=child.modality,
                child_content=child.content,
                parent_content=parent_text,
                created_at=child.created_at,
                topic_key=child.topic_key,
                version_status=child.version_status,
                tags=child.tags,
                wikilinks=child.wikilinks,
                image_url=child.image_url,
            )
            cand_map[cid] = rc
            return rc

        for rank_i, (cid, score) in enumerate(dense_hits, 1):
            rc = _ensure_cand(cid)
            if rc:
                rc.dense_score = round(score, 4)
                rc.dense_rank = rank_i
                if "dense" not in rc.recall_channels:
                    rc.recall_channels.append("dense")
                if rank_i <= self.graph_seed_top_n and rc.doc_id not in seed_docs_ordered:
                    seed_docs_ordered.append(rc.doc_id)

        for rank_i, (cid, score) in enumerate(bm25_hits, 1):
            rc = _ensure_cand(cid)
            if rc:
                rc.bm25_score = round(score, 4)
                rc.bm25_rank = rank_i
                if "bm25" not in rc.recall_channels:
                    rc.recall_channels.append("bm25")
                if rank_i <= 2 and len(seed_docs_ordered) < self.graph_seed_top_n + 1 and rc.doc_id not in seed_docs_ordered:
                    seed_docs_ordered.append(rc.doc_id)

        # 3. 1-Hop Bidirectional [[WikiLink]] & Topic Evolution Graph Expansion
        graph_added = 0
        if flags["graph"] and seed_docs_ordered:
            graph_neighbors = self.meta_store.expand_1hop_neighbors(
                seed_docs_ordered[: self.graph_seed_top_n],
                max_neighbors=self.graph_max_neighbors * recall_multiplier,
            )
            for g_rank, (g_child, g_weight, via_desc) in enumerate(graph_neighbors, 1):
                rc = _ensure_cand(g_child.chunk_id)
                if rc:
                    rc.graph_score = g_weight
                    rc.graph_via = via_desc
                    if "graph_1hop" not in rc.recall_channels:
                        rc.recall_channels.append("graph_1hop")
                    # Store virtual rank in graph channel for RRF
                    rc.rrf_score += float(self.rrf_weights.get("graph", 0.75)) * g_weight / (self.rrf_k + g_rank)
                    graph_added += 1

        # 4. Weighted RRF Fusion across Dense + BM25 + 1-Hop Graph
        w_dense = float(self.rrf_weights.get("dense", 1.0))
        w_bm25 = float(self.rrf_weights.get("bm25", 0.85))

        for rc in cand_map.values():
            s = rc.rrf_score  # already has graph contribution if any
            if rc.dense_rank is not None:
                s += w_dense / (self.rrf_k + rc.dense_rank)
            if rc.bm25_rank is not None:
                s += w_bm25 / (self.rrf_k + rc.bm25_rank)
            rc.rrf_score = round(s, 6)

        # Deduplicate at parent_id level when parent_child is enabled so Top-K doesn't fill with 3 sub-chunks of the same paragraph
        if flags["parent_child"]:
            best_by_parent: Dict[str, RetrievalCandidate] = {}
            for rc in sorted(cand_map.values(), key=lambda x: x.rrf_score, reverse=True):
                if rc.parent_id not in best_by_parent:
                    best_by_parent[rc.parent_id] = rc
                else:
                    # Merge recall channels for telemetry transparency
                    existing = best_by_parent[rc.parent_id]
                    for ch in rc.recall_channels:
                        if ch not in existing.recall_channels:
                            existing.recall_channels.append(ch)
                    if rc.image_url and not existing.image_url:
                        existing.image_url = rc.image_url
            fused_pool = list(best_by_parent.values())
        else:
            fused_pool = sorted(cand_map.values(), key=lambda x: x.rrf_score, reverse=True)

        rerank_window = max(10, flags["top_k"] * 2)
        shortlist = fused_pool[:rerank_window]

        trace.append(
            TraceStep(
                stage=f"{stage_prefix}multi_recall_and_rrf",
                elapsed_ms=round((time.perf_counter() - t_rec) * 1000, 2),
                detail={
                    "dense_hits": len(dense_hits),
                    "bm25_hits": len(bm25_hits),
                    "graph_1hop_hits": graph_added,
                    "unique_candidates": len(shortlist),
                },
            )
        )

        # 5. Cross-Encoder Reranking (always scores against original user intent to prevent CRAG rewrite drift!)
        t_rerank = time.perf_counter()
        scoring_q = rerank_query or search_query
        if flags["rerank"] and shortlist:
            passages = [
                f"{c.doc_title} ({c.header_path} | {c.created_at}):\n{c.parent_content if flags['parent_child'] else c.child_content}"
                for c in shortlist
            ]
            raw_scores = self.reranker.score_pairs(scoring_q, passages)
            for c, sc in zip(shortlist, raw_scores):
                # Combine Cross-Encoder confidence with subtle RRF structural tie-breaker
                c.rerank_raw_score = round(float(sc), 4)
        else:
            # When Rerank is disabled (ablation): calibrate RRF / Dense cosine into [0, 1] confidence range
            for c in shortlist:
                base_conf = c.dense_score if c.dense_score > 0 else min(0.85, c.rrf_score * 32.0)
                c.rerank_raw_score = round(float(base_conf), 4)

        ranked = self.conflict_engine.apply_temporal_scores(
            shortlist, enable_temporal=bool(flags["temporal"])
        )

        trace.append(
            TraceStep(
                stage=f"{stage_prefix}rerank_and_temporal",
                elapsed_ms=round((time.perf_counter() - t_rerank) * 1000, 2),
                detail={
                    "reranker": self.reranker.name if flags["rerank"] else "disabled_rrf_only",
                    "temporal_decay": bool(flags["temporal"]),
                    "top1_raw_conf": ranked[0].rerank_raw_score if ranked else 0.0,
                    "top1_final_score": ranked[0].final_score if ranked else 0.0,
                },
            )
        )
        return ranked

    def query(
        self,
        user_query: str,
        overrides: Optional[PipelineOverrides] = None,
    ) -> QueryResponse:
        t_start = time.perf_counter()
        ov = overrides or PipelineOverrides()
        flags = self._resolve_flags(ov)
        config_sig = self._flags_signature(flags, ov.skip_llm_generation)
        trace: List[TraceStep] = []

        # Stage 1: Lightweight Intent Router
        t_intent = time.perf_counter()
        intent = self.llm.classify_intent(user_query)
        trace.append(
            TraceStep(
                stage="intent_router",
                elapsed_ms=round((time.perf_counter() - t_intent) * 1000, 2),
                detail={"intent": intent},
            )
        )
        if intent == "chitchat":
            return QueryResponse(
                query=user_query,
                intent="chitchat",
                answer="你好！我是 **ChronoGraph-RAG** 个人多模态知识库助手，支持复杂 PDF/图表检索、`[[双链]]` 跨笔记多跳追踪与新旧笔记版本冲突识别。请直接向我提问知识库中的技术问题！",
                confidence=1.0,
                total_elapsed_ms=round((time.perf_counter() - t_start) * 1000, 2),
                pipeline_trace=trace,
            )

        # Stage 2: L1 Exact Cache Check (before embedding query)
        if ov.use_cache:
            cached_resp, layer = self.cache_manager.get(user_query, config_sig, query_vec=None)
            if cached_resp is not None:
                cached_resp.total_elapsed_ms = round((time.perf_counter() - t_start) * 1000, 2)
                cached_resp.pipeline_trace.insert(
                    0, TraceStep(stage="cache_short_circuit", elapsed_ms=cached_resp.total_elapsed_ms, detail={"layer": layer})
                )
                return cached_resp

        # Embed Query (uses Embedder's internal LRU cache too)
        t_emb = time.perf_counter()
        query_vec = self.embedder.embed_query(user_query)
        trace.append(
            TraceStep(
                stage="query_embedding",
                elapsed_ms=round((time.perf_counter() - t_emb) * 1000, 2),
                detail={"dim": len(query_vec)},
            )
        )

        # L2 Semantic Vector Cache Check
        if ov.use_cache:
            cached_resp, layer = self.cache_manager.get(user_query, config_sig, query_vec=query_vec)
            if cached_resp is not None:
                cached_resp.total_elapsed_ms = round((time.perf_counter() - t_start) * 1000, 2)
                cached_resp.pipeline_trace.insert(
                    0, TraceStep(stage="cache_short_circuit", elapsed_ms=cached_resp.total_elapsed_ms, detail={"layer": layer})
                )
                return cached_resp

        # Stage 3 & 4: First-Pass Retrieval + RRF + Rerank + Temporal Calibration
        ranked = self._retrieve_and_rank_once(user_query, query_vec, flags, trace)
        top1_conf = max((c.rerank_raw_score for c in ranked[:2]), default=0.0)

        # Stage 5: CRAG Low-Confidence Secondary Retrieval & Unanswerable Refusal Guard
        rewritten_query: Optional[str] = None
        triggered_crag = False

        if flags["crag"] and top1_conf < self.low_conf_threshold:
            t_crag = time.perf_counter()
            triggered_crag = True
            weak_titles = [c.doc_title for c in ranked[:3]]
            rewritten_query = self.llm.rewrite_query_for_crag(user_query, weak_titles)
            trace.append(
                TraceStep(
                    stage="crag_query_rewrite",
                    elapsed_ms=round((time.perf_counter() - t_crag) * 1000, 2),
                    detail={"initial_conf": top1_conf, "rewritten_query": rewritten_query},
                )
            )
            retry_vec = self.embedder.embed_query(rewritten_query)
            retry_ranked = self._retrieve_and_rank_once(
                rewritten_query,
                retry_vec,
                flags,
                trace,
                recall_multiplier=2,
                stage_prefix="crag_retry_",
                rerank_query=user_query,
            )
            retry_conf = max((c.rerank_raw_score for c in retry_ranked[:2]), default=0.0)
            if retry_conf > top1_conf:
                ranked = retry_ranked
                top1_conf = retry_conf

        top_k_cands = ranked[: flags["top_k"]]

        # Refusal Guard: prevents hallucinating on out-of-domain questions not in the personal KB
        if not top_k_cands or (flags["crag"] and top1_conf < self.refusal_threshold):
            refusal_ans = (
                "【无答案拒答保护】当前个人知识库中未检索到与该问题高置信度匹配的记录"
                f"（最高精排置信度 `{top1_conf:.3f}` < 拒答阈值 `{self.refusal_threshold}`）。"
                "为避免编造事实，系统已拦截幻觉生成；建议补充相关笔记或换用更具体的技术关键词重试。"
            )
            return QueryResponse(
                query=user_query,
                rewritten_query=rewritten_query,
                intent="refused",
                answer=refusal_ans,
                confidence=round(top1_conf, 4),
                triggered_crag_retry=triggered_crag,
                refused=True,
                total_elapsed_ms=round((time.perf_counter() - t_start) * 1000, 2),
                candidates_trace=top_k_cands,
                pipeline_trace=trace,
            )

        # Stage 6: Cross-Period Knowledge Conflict Detection
        t_conf = time.perf_counter()
        conflicts = (
            self.conflict_engine.detect_conflicts(top_k_cands, self.meta_store)
            if flags["temporal"]
            else []
        )
        # Ensure newer conflict peer is present in top_k_cands context if pulled via topic_key
        existing_cids = {c.chunk_id for c in top_k_cands}
        for cf in conflicts:
            for peer_cid in (cf.newer_chunk_id, cf.older_chunk_id):
                if peer_cid not in existing_cids:
                    child_obj = self.meta_store.get_child_by_id(peer_cid)
                    if child_obj:
                        parent_obj = self.meta_store.get_parent_by_id(child_obj.parent_id)
                        top_k_cands.append(
                            RetrievalCandidate(
                                chunk_id=child_obj.chunk_id,
                                parent_id=child_obj.parent_id,
                                doc_id=child_obj.doc_id,
                                doc_title=child_obj.doc_title,
                                header_path=child_obj.header_path,
                                modality=child_obj.modality,
                                child_content=child_obj.content,
                                parent_content=parent_obj.content if parent_obj else child_obj.content,
                                created_at=child_obj.created_at,
                                topic_key=child_obj.topic_key,
                                version_status=child_obj.version_status,
                                image_url=child_obj.image_url,
                                recall_channels=["temporal_conflict_peer"],
                            )
                        )
                        existing_cids.add(peer_cid)

        trace.append(
            TraceStep(
                stage="temporal_conflict_check",
                elapsed_ms=round((time.perf_counter() - t_conf) * 1000, 2),
                detail={"conflicts_detected": len(conflicts)},
            )
        )

        # Stage 7: Grounded Answer Generation & [Chunk_ID] Citation Audit
        answer_text = ""
        cited_ids: Set[str] = set()
        valid_cids = {c.chunk_id for c in top_k_cands}

        if not ov.skip_llm_generation:
            t_gen = time.perf_counter()
            raw_answer = self.llm.generate_grounded_answer(user_query, top_k_cands, conflicts)
            # Citation Verification: audit all [chunk_xxxx] tags and strip hallucinated fake IDs
            found_tags = CITATION_TAG_RE.findall(raw_answer)
            hallucinated_tags = [t for t in found_tags if t not in valid_cids]
            cleaned_answer = raw_answer
            for bad_t in hallucinated_tags:
                cleaned_answer = cleaned_answer.replace(f"[{bad_t}]", "")
            cited_ids = {t for t in found_tags if t in valid_cids}
            if not cited_ids and top_k_cands:
                # Ensure primary evidence source badge is explicitly attached if model omitted bracket format
                cleaned_answer = f"{cleaned_answer}\n\n> 主要依据来源：`[{top_k_cands[0].chunk_id}]`"
                cited_ids.add(top_k_cands[0].chunk_id)
            answer_text = cleaned_answer
            trace.append(
                TraceStep(
                    stage="llm_generation_and_citation_audit",
                    elapsed_ms=round((time.perf_counter() - t_gen) * 1000, 2),
                    detail={
                        "verified_citations": len(cited_ids),
                        "stripped_hallucinated_tags": len(hallucinated_tags),
                    },
                )
            )

        citations = [
            CitationItem(
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                doc_title=c.doc_title,
                header_path=c.header_path,
                created_at=c.created_at,
                modality=c.modality,
                version_status=c.version_status,
                score=c.final_score,
                excerpt=c.parent_content[:220] + ("..." if len(c.parent_content) > 220 else ""),
                image_url=c.image_url,
                verified_in_answer=(c.chunk_id in cited_ids),
            )
            for c in top_k_cands
        ]

        resp = QueryResponse(
            query=user_query,
            rewritten_query=rewritten_query,
            intent="knowledge_qa",
            answer=answer_text,
            confidence=round(top1_conf, 4),
            triggered_crag_retry=triggered_crag,
            refused=False,
            cache_hit=False,
            total_elapsed_ms=round((time.perf_counter() - t_start) * 1000, 2),
            citations=citations,
            conflicts=conflicts,
            candidates_trace=top_k_cands,
            pipeline_trace=trace,
        )

        # Register in Layered Cache with Reverse-Index `Doc_ID -> Cache_Key` bindings
        if ov.use_cache and not ov.skip_llm_generation:
            contributing_docs = {c.doc_id for c in top_k_cands}
            self.cache_manager.put(
                user_query, config_sig, resp, doc_ids=contributing_docs, query_vec=query_vec
            )

        return resp
