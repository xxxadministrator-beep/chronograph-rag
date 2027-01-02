from __future__ import annotations

from dataclasses import dataclass
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import jieba

from src.indexing.hash_store import MetadataAndGraphStore, classify_degree_bucket
from src.indexing.hybrid_store import HybridIndexManager
from src.models.embedder import BaseEmbedder
from src.models.llm import LLMClient
from src.models.reranker import BaseReranker
from src.models.schema import (
    ChildChunk,
    CitationItem,
    QueryResponse,
    RetrievalCandidate,
    TemporalIntentResult,
    TraceStep,
)
from src.retrieval.cache import LayeredCacheManager
from src.retrieval.conflict import TemporalConflictEngine, compute_conflict_entropy, parse_iso_date
from src.retrieval.graph_debias import DegreeDebiasedGraphExpander
from src.retrieval.implicit_conflict import ImplicitConflictDetector
from src.retrieval.temporal_intent import TemporalIntentClassifier

CITATION_TAG_RE = re.compile(r"\[(chunk_[a-f0-9]{8,12})\]")
NUMERIC_TOKEN_RE = re.compile(r"(?<![a-z0-9])(\d+(?:\.\d+)?)(?:\s*(?:ms|s|sec|min|h|kb|mb|gb|tb|%|％|qps|rps|tps|次|秒|分钟|小时|个|条|份))?", re.IGNORECASE)
ALNUM_TERM_RE = re.compile(r"[a-z0-9][a-z0-9_\-\.%]{1,}", re.IGNORECASE)
SENTENCE_SPLIT_RE = re.compile(r"(?:[。！？!?；;\n]+|(?<!\d)\.(?!\d)\s+)")

AUDIT_STOPWORDS: Set[str] = {
    "的", "了", "在", "是", "和", "与", "为", "至", "于", "将", "对", "中", "上", "下", "及", "并", "且",
    "根据", "资料", "显示", "如下", "结论", "当前", "目前", "系统", "采用", "使用", "进行", "通过", "可以",
    "因为", "所以", "但是", "同时", "此外", "主要", "包括", "如下", "方面", "问题", "建议",
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has", "been",
    "which", "into", "over", "also", "more", "than", "their", "there", "these", "those", "used", "using",
}


def _extract_audit_features(text: str) -> Tuple[Set[str], Set[str]]:
    """Extracts (content_terms, numeric_values) for ALCE-style sentence-level citation verification."""
    low = text.lower()
    alnum = {t for t in ALNUM_TERM_RE.findall(low) if t not in AUDIT_STOPWORDS}
    zh = {
        t.strip()
        for t in jieba.lcut_for_search(low)
        if len(t.strip()) >= 2 and t.strip() not in AUDIT_STOPWORDS and not t.strip().isdigit()
    }
    nums = {m.group(1) for m in NUMERIC_TOKEN_RE.finditer(low)}
    return (alnum | zh), nums


def _chunk_supports_sentence(claim_text: str, cand: RetrievalCandidate) -> bool:
    """
    Lightweight deterministic ALCE-style lexical + numeric entailment overlap check.
    Verifies whether the cited chunk genuinely contains the entities/terms and key numbers
    asserted by the citing sentence.
    """
    claim_terms, claim_nums = _extract_audit_features(claim_text)
    if not claim_terms and not claim_nums:
        return False

    evidence_text = f"{cand.doc_title} {cand.header_path} {cand.parent_content} {cand.child_content}"
    ev_low = evidence_text.lower()
    ev_terms, ev_nums = _extract_audit_features(evidence_text)

    matched_terms = claim_terms & ev_terms
    # Substring fallback for technical tokens / CJK phrases segmented differently by jieba
    for t in claim_terms - matched_terms:
        if len(t) >= 2 and t in ev_low:
            matched_terms.add(t)

    term_overlap = len(matched_terms) / max(1, len(claim_terms)) if claim_terms else 0.0

    if claim_nums:
        matched_nums = {n for n in claim_nums if n in ev_nums or n in ev_low}
        num_hit_ratio = len(matched_nums) / len(claim_nums)
        if num_hit_ratio >= 0.5 and (len(matched_terms) >= 2 or term_overlap >= 0.20):
            return True
        if num_hit_ratio > 0.0 and term_overlap >= 0.35:
            return True
        return False

    if len(matched_terms) >= 2 and term_overlap >= 0.20:
        return True
    if len(claim_terms) <= 3 and len(matched_terms) >= 1 and term_overlap >= 0.33:
        return True
    return False


def audit_citations(
    raw_answer: str,
    candidates: List[RetrievalCandidate],
) -> Tuple[str, Dict[str, Any]]:
    """
    Honest ALCE-style Citation Auditor for ChronoDebias.

    Guarantees:
      - NEVER auto-injects top-1 chunk_id into `cleaned_answer` or `verified_citation_ids`!
      - Records `raw_cited_ids` (all chunk tags emitted by the LLM), `hallucinated_citation_ids`
        (emitted IDs not in context, stripped from `cleaned_answer`), and `verified_citation_ids`
        (valid emitted IDs whose chunk content supports the citing sentence).
      - Computes:
          * `citation_precision`: fraction of emitted citation occurrences that exist in context AND
            support their citing sentence via lexical/numeric entailment overlap (0.0 if none emitted).
          * `citation_recall`: fraction of factual answer sentences carrying at least one verified
            supporting citation (0.0 if none emitted or no factual sentences).
    """
    cand_map: Dict[str, RetrievalCandidate] = {c.chunk_id: c for c in candidates}
    valid_cids = set(cand_map.keys())

    all_raw_tags = CITATION_TAG_RE.findall(raw_answer)
    raw_cited_ids = list(dict.fromkeys(all_raw_tags))
    hallucinated_ids = list(dict.fromkeys(t for t in all_raw_tags if t not in valid_cids))

    cleaned_answer = raw_answer
    for bad_t in hallucinated_ids:
        cleaned_answer = cleaned_answer.replace(f"[{bad_t}]", "")
    cleaned_answer = re.sub(r"[ \t]{2,}", " ", cleaned_answer).strip()

    # Split into factual sentences and attach standalone trailing citation lines to preceding sentence
    raw_segments = [seg.strip() for seg in SENTENCE_SPLIT_RE.split(raw_answer) if seg.strip()]
    sentences: List[str] = []
    for seg in raw_segments:
        text_no_tags = CITATION_TAG_RE.sub("", seg).strip()
        text_alnum_cjk = re.sub(r"[\s\W_]+", "", text_no_tags)
        if not text_alnum_cjk and CITATION_TAG_RE.search(seg):
            if sentences:
                sentences[-1] = f"{sentences[-1]} {seg}"
            else:
                sentences.append(seg)
            continue
        # Skip markdown divider lines or ultra-short non-factual headings
        if len(text_alnum_cjk) < 6 and not CITATION_TAG_RE.search(seg):
            continue
        sentences.append(seg)

    total_emitted = 0
    supported_emitted = 0
    factual_sentences = 0
    supported_sentences = 0
    verified_set: Set[str] = set()

    for sent in sentences:
        tags = CITATION_TAG_RE.findall(sent)
        claim_text = CITATION_TAG_RE.sub("", sent).strip()
        claim_core = re.sub(r"[\s\W_]+", "", claim_text)
        is_factual = len(claim_core) >= 6
        if is_factual:
            factual_sentences += 1

        sent_supported = False
        for tag in tags:
            total_emitted += 1
            if tag in valid_cids and _chunk_supports_sentence(claim_text, cand_map[tag]):
                supported_emitted += 1
                verified_set.add(tag)
                sent_supported = True

        if is_factual and sent_supported:
            supported_sentences += 1

    verified_citation_ids = [t for t in raw_cited_ids if t in verified_set]
    precision = round(supported_emitted / total_emitted, 4) if total_emitted > 0 else 0.0
    recall = round(supported_sentences / factual_sentences, 4) if factual_sentences > 0 else 0.0

    return cleaned_answer, {
        "raw_cited_ids": raw_cited_ids,
        "hallucinated_citation_ids": hallucinated_ids,
        "verified_citation_ids": verified_citation_ids,
        "citation_precision": precision,
        "citation_recall": recall,
        "total_emitted_citations": total_emitted,
        "supported_emitted_citations": supported_emitted,
        "factual_sentences": factual_sentences,
        "supported_sentences": supported_sentences,
    }


@dataclass
class PipelineOverrides:
    """Pluggable single-variable feature switches for interactive X-Ray testing and quantitative Ablation Studies."""
    enable_hybrid_bm25: Optional[bool] = None
    enable_parent_child: bool = True
    enable_graph_expansion: Optional[bool] = None
    enable_degree_debiasing: Optional[bool] = None
    debias_gamma: Optional[float] = None
    enable_semantic_graph_gate: Optional[bool] = None
    enable_rerank: Optional[bool] = None
    enable_temporal_decay: Optional[bool] = None
    enable_temporal_intent_gate: Optional[bool] = None
    enable_implicit_conflict: Optional[bool] = None
    allow_oracle_topic_lookup: Optional[bool] = None
    enable_crag_rewrite: Optional[bool] = None
    enable_crag_refusal: Optional[bool] = None
    enable_crag_fallback: Optional[bool] = None  # Legacy alias controlling both crag_rewrite & crag_refusal when those are None
    use_cache: bool = True
    skip_llm_generation: bool = False
    top_k: Optional[int] = None


class ChronoGraphPipeline:
    """
    ChronoDebias End-to-End Adaptive Graph-Temporal RAG Pipeline:
      1. Lightweight Intent Router + Query Temporal Intent Gating (latest / historical / diachronic).
      2. Two-Tier Cache Lookup (L1 Exact Hash + L2 Semantic Vector >= 0.965) keyed by full ablation signature.
      3. Multi-Channel Recall: Dense (BGE-M3) + Sparse (BM25) + Degree-Debiased Semantically Gated 1-Hop Graph Expansion.
      4. Weighted Reciprocal Rank Fusion (RRF) + Parent-Child Context Deduplication.
      5. Cross-Encoder Neural Reranking + Temporal Intent-Gated Recency Scoring.
      6. Conflict-Aware Three-Zone CRAG State Machine:
         - HIGH_CONF_DIRECT (standard LLM tier)
         - CONFLICT_ARBITRATION (explicit + zero-metadata implicit conflict + H_conflict -> flagship LLM tier)
         - LOW_CONF_REWRITE (secondary expanded retrieval)
         - REFUSED_UNANSWERABLE (abstention guard)
      7. Grounded Generation + Honest ALCE-Style Sentence-Level Citation Verification (zero fake fallback tags).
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
        self.default_degree_debiasing = bool(r_cfg.get("enable_degree_debiasing", True))
        self.default_debias_gamma = float(r_cfg.get("debias_gamma", 1.0))
        self.default_semantic_graph_gate = bool(r_cfg.get("enable_semantic_graph_gate", True))
        self.graph_seed_top_n = int(r_cfg.get("graph_seed_top_n", 4))
        self.graph_max_neighbors = int(r_cfg.get("graph_max_neighbors", 6))
        self.rrf_k = int(r_cfg.get("rrf_k", 60))
        self.rrf_weights = r_cfg.get("rrf_weights", {"dense": 1.0, "bm25": 0.85, "graph": 0.75})
        self.default_rerank = bool(r_cfg.get("enable_rerank", True))
        self.default_top_k = int(r_cfg.get("rerank_top_k", 5))

        # Temporal intent gating & implicit conflict settings (aligned with config.yaml)
        self.default_temporal = bool(r_cfg.get("enable_temporal_decay", True))
        self.default_temporal_intent_gate = bool(r_cfg.get("enable_temporal_intent_gate", True))
        self.default_implicit_conflict = bool(r_cfg.get("enable_implicit_conflict", True))
        self.default_allow_oracle_topic_lookup = bool(r_cfg.get("allow_oracle_topic_lookup", False))
        self.alpha_latest = float(r_cfg.get("temporal_alpha_latest", 1.0))
        self.alpha_historical = float(r_cfg.get("temporal_alpha_historical", 0.0))
        self.alpha_diachronic = float(r_cfg.get("temporal_alpha_diachronic", 0.3))
        self.configured_ref_date: Optional[str] = r_cfg.get("temporal_reference_date") or None

        # CRAG thresholds (aligned with config.yaml)
        legacy_crag = bool(r_cfg.get("enable_crag_fallback", True))
        self.default_crag_rewrite = bool(r_cfg.get("enable_crag_rewrite", legacy_crag))
        self.default_crag_refusal = bool(r_cfg.get("enable_crag_refusal", legacy_crag))
        self.low_conf_threshold = float(r_cfg.get("low_confidence_threshold", 0.25))
        self.refusal_threshold = float(r_cfg.get("refusal_threshold", 0.08))
        self.conflict_entropy_threshold = float(r_cfg.get("conflict_entropy_threshold", 0.35))

        # Modular ChronoDebias engines
        self.graph_expander = DegreeDebiasedGraphExpander(
            meta_store=self.meta_store,
            index_manager=self.index_manager,
            default_gamma=self.default_debias_gamma,
            enable_degree_debiasing=self.default_degree_debiasing,
            enable_semantic_graph_gate=self.default_semantic_graph_gate,
        )

        self.temporal_intent_classifier = TemporalIntentClassifier(
            mode=str(r_cfg.get("temporal_intent_mode", "deterministic")),  # type: ignore[arg-type]
            llm_client=self.llm,
            alpha_latest=self.alpha_latest,
            alpha_historical=self.alpha_historical,
            alpha_diachronic=self.alpha_diachronic,
        )

        self.implicit_conflict_detector = ImplicitConflictDetector(
            min_day_gap=int(r_cfg.get("implicit_conflict_min_day_gap", 14)),
            sim_threshold=float(r_cfg.get("implicit_conflict_sim_threshold", 0.62)),
            theta_c=float(r_cfg.get("implicit_conflict_threshold", 0.55)),
            backend=str(r_cfg.get("implicit_conflict_backend", "heuristic")),  # type: ignore[arg-type]
            llm_client=self.llm,
        )

        self.conflict_engine = TemporalConflictEngine(
            alpha=self.alpha_latest,
            half_life_days=float(r_cfg.get("temporal_half_life_days", 365.0)),
            reference_date=self.configured_ref_date,
            dep_penalty=float(r_cfg.get("temporal_dep_penalty", 0.55)),
            historical_align_boost=float(r_cfg.get("temporal_historical_align_boost", 0.12)),
            implicit_detector=self.implicit_conflict_detector,
        )

    def _resolve_flags(self, ov: PipelineOverrides) -> Dict[str, Any]:
        if ov.enable_crag_rewrite is not None:
            crag_rewrite = bool(ov.enable_crag_rewrite)
        elif ov.enable_crag_fallback is not None:
            crag_rewrite = bool(ov.enable_crag_fallback)
        else:
            crag_rewrite = self.default_crag_rewrite

        if ov.enable_crag_refusal is not None:
            crag_refusal = bool(ov.enable_crag_refusal)
        elif ov.enable_crag_fallback is not None:
            crag_refusal = bool(ov.enable_crag_fallback)
        else:
            crag_refusal = self.default_crag_refusal

        return {
            "bm25": self.default_hybrid_bm25 if ov.enable_hybrid_bm25 is None else bool(ov.enable_hybrid_bm25),
            "parent_child": bool(ov.enable_parent_child),
            "graph": self.default_graph_exp if ov.enable_graph_expansion is None else bool(ov.enable_graph_expansion),
            "degree_debiasing": (
                self.default_degree_debiasing if ov.enable_degree_debiasing is None else bool(ov.enable_degree_debiasing)
            ),
            "debias_gamma": self.default_debias_gamma if ov.debias_gamma is None else float(ov.debias_gamma),
            "semantic_graph_gate": (
                self.default_semantic_graph_gate
                if ov.enable_semantic_graph_gate is None
                else bool(ov.enable_semantic_graph_gate)
            ),
            "rerank": self.default_rerank if ov.enable_rerank is None else bool(ov.enable_rerank),
            "temporal": self.default_temporal if ov.enable_temporal_decay is None else bool(ov.enable_temporal_decay),
            "temporal_intent_gate": (
                self.default_temporal_intent_gate
                if ov.enable_temporal_intent_gate is None
                else bool(ov.enable_temporal_intent_gate)
            ),
            "implicit_conflict": (
                self.default_implicit_conflict
                if ov.enable_implicit_conflict is None
                else bool(ov.enable_implicit_conflict)
            ),
            "allow_oracle_topic_lookup": (
                self.default_allow_oracle_topic_lookup
                if ov.allow_oracle_topic_lookup is None
                else bool(ov.allow_oracle_topic_lookup)
            ),
            "crag_rewrite": crag_rewrite,
            "crag_refusal": crag_refusal,
            "top_k": int(ov.top_k) if ov.top_k is not None else self.default_top_k,
        }

    @staticmethod
    def _flags_signature(flags: Dict[str, Any], skip_llm: bool) -> str:
        return (
            f"b={int(flags['bm25'])}|pc={int(flags['parent_child'])}|g={int(flags['graph'])}|"
            f"dd={int(flags['degree_debiasing'])}|gm={flags['debias_gamma']:.3f}|sg={int(flags['semantic_graph_gate'])}|"
            f"r={int(flags['rerank'])}|t={int(flags['temporal'])}|tig={int(flags['temporal_intent_gate'])}|"
            f"ic={int(flags['implicit_conflict'])}|ot={int(flags['allow_oracle_topic_lookup'])}|"
            f"crw={int(flags['crag_rewrite'])}|cref={int(flags['crag_refusal'])}|"
            f"k={flags['top_k']}|nollm={int(skip_llm)}"
        )

    def _dynamic_reference_date(self) -> Optional[str]:
        if self.configured_ref_date:
            return self.configured_ref_date
        return self.meta_store.get_max_doc_date()

    def _retrieve_and_rank_once(
        self,
        search_query: str,
        query_vec: List[float],
        flags: Dict[str, Any],
        trace: List[TraceStep],
        intent_res: TemporalIntentResult,
        ref_date_str: Optional[str],
        doc_in_degrees: Dict[str, int],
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

        # Collect candidate records & seed doc_ids for 1-Hop Bidirectional Graph Expansion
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
            deg_in = doc_in_degrees.get(child.doc_id, 0)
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
                graph_in_degree=deg_in,
                graph_degree_bucket=classify_degree_bucket(deg_in),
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

        # 3. Degree-Debiased & Semantically Gated Bidirectional 1-Hop Graph Expansion
        graph_added = 0
        if flags["graph"] and seed_docs_ordered:
            graph_hits = self.graph_expander.expand(
                seed_doc_ids=seed_docs_ordered[: self.graph_seed_top_n],
                query_vec=query_vec,
                max_neighbors=self.graph_max_neighbors * recall_multiplier,
                enable_degree_debiasing=flags["degree_debiasing"],
                debias_gamma=flags["debias_gamma"],
                enable_semantic_graph_gate=flags["semantic_graph_gate"],
                allow_oracle_topic_lookup=flags["allow_oracle_topic_lookup"],
            )
            for g_rank, gh in enumerate(graph_hits, 1):
                rc = _ensure_cand(gh.chunk.chunk_id)
                if rc:
                    rc.graph_score = round(gh.graph_score, 4)
                    rc.graph_raw_weight = round(gh.raw_edge_weight, 4)
                    rc.graph_semantic_sim = round(gh.semantic_sim, 4)
                    rc.graph_in_degree = gh.in_degree
                    rc.graph_degree_bucket = gh.degree_bucket
                    rc.graph_via = gh.via_desc
                    if "graph_1hop" not in rc.recall_channels:
                        rc.recall_channels.append("graph_1hop")
                    rc.rrf_score += (
                        float(self.rrf_weights.get("graph", 0.75))
                        * gh.graph_score
                        / (self.rrf_k + g_rank)
                    )
                    graph_added += 1

        # 4. Weighted RRF Fusion across Dense + BM25 + Debiased Graph
        w_dense = float(self.rrf_weights.get("dense", 1.0))
        w_bm25 = float(self.rrf_weights.get("bm25", 0.85))

        for rc in cand_map.values():
            s = rc.rrf_score
            if rc.dense_rank is not None:
                s += w_dense / (self.rrf_k + rc.dense_rank)
            if rc.bm25_rank is not None:
                s += w_bm25 / (self.rrf_k + rc.bm25_rank)
            rc.rrf_score = round(s, 6)

        # Deduplicate at parent_id level when parent_child is enabled
        if flags["parent_child"]:
            best_by_parent: Dict[str, RetrievalCandidate] = {}
            for rc in sorted(cand_map.values(), key=lambda x: x.rrf_score, reverse=True):
                if rc.parent_id not in best_by_parent:
                    best_by_parent[rc.parent_id] = rc
                else:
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
                    "degree_debiasing": flags["degree_debiasing"],
                    "debias_gamma": flags["debias_gamma"],
                    "semantic_graph_gate": flags["semantic_graph_gate"],
                    "unique_candidates": len(shortlist),
                },
            )
        )

        # 5. Cross-Encoder Reranking (always scores against original user query to prevent CRAG rewrite drift)
        t_rerank = time.perf_counter()
        scoring_q = rerank_query or search_query
        if flags["rerank"] and shortlist:
            passages = [
                f"{c.doc_title} ({c.header_path} | {c.created_at}):\n"
                f"{c.parent_content if flags['parent_child'] else c.child_content}"
                for c in shortlist
            ]
            raw_scores = self.reranker.score_pairs(scoring_q, passages)
            for c, sc in zip(shortlist, raw_scores):
                c.rerank_raw_score = round(float(sc), 4)
        else:
            for c in shortlist:
                base_conf = c.dense_score if c.dense_score > 0 else min(0.85, c.rrf_score * 32.0)
                c.rerank_raw_score = round(float(base_conf), 4)

        ranked = self.conflict_engine.apply_temporal_scores(
            shortlist,
            enable_temporal=bool(flags["temporal"]),
            intent_result=intent_res,
            reference_date=ref_date_str,
        )

        trace.append(
            TraceStep(
                stage=f"{stage_prefix}rerank_and_temporal",
                elapsed_ms=round((time.perf_counter() - t_rerank) * 1000, 2),
                detail={
                    "reranker": self.reranker.name if flags["rerank"] else "disabled_rrf_only",
                    "temporal_decay": bool(flags["temporal"]),
                    "temporal_intent": intent_res.intent,
                    "temporal_alpha": intent_res.alpha,
                    "target_year": intent_res.target_year,
                    "reference_date": ref_date_str,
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

        # Stage 1: Lightweight Intent Router & Query Temporal Intent Gating
        t_intent = time.perf_counter()
        intent = self.llm.classify_intent(user_query)
        ref_date_str = self._dynamic_reference_date()
        ref_year = parse_iso_date(ref_date_str).year if ref_date_str else 2026

        if flags["temporal_intent_gate"]:
            intent_res = self.temporal_intent_classifier.classify(user_query, reference_year=ref_year)
        else:
            intent_res = TemporalIntentResult(
                intent="latest",
                alpha=self.alpha_latest,
                target_year=None,
                target_date=None,
                confidence=1.0,
                matched_cues=["intent_gate_disabled"],
                classifier_mode="deterministic",
            )

        trace.append(
            TraceStep(
                stage="intent_router",
                elapsed_ms=round((time.perf_counter() - t_intent) * 1000, 2),
                detail={
                    "intent": intent,
                    "temporal_intent": intent_res.intent,
                    "temporal_alpha": intent_res.alpha,
                    "target_year": intent_res.target_year,
                    "matched_cues": intent_res.matched_cues,
                },
            )
        )
        if intent == "chitchat":
            return QueryResponse(
                query=user_query,
                intent="chitchat",
                temporal_intent=intent_res.intent,
                temporal_alpha=intent_res.alpha,
                target_year=intent_res.target_year,
                answer="你好！我是 **ChronoDebias (ChronoGraph-RAG)** 个人多模态知识库助手，支持复杂 PDF/图表检索、度去偏 `[[双链]]` 多跳追踪与零元数据跨期版本冲突识别。请直接向我提问知识库中的技术问题！",
                confidence=1.0,
                crag_state="HIGH_CONF_DIRECT",
                recommended_llm_tier="standard",
                total_elapsed_ms=round((time.perf_counter() - t_start) * 1000, 2),
                pipeline_trace=trace,
            )

        # Stage 2: L1 Exact Cache Check (before embedding query)
        if ov.use_cache:
            cached_resp, layer = self.cache_manager.get(user_query, config_sig, query_vec=None)
            if cached_resp is not None:
                cached_resp.total_elapsed_ms = round((time.perf_counter() - t_start) * 1000, 2)
                cached_resp.pipeline_trace.insert(
                    0,
                    TraceStep(
                        stage="cache_short_circuit",
                        elapsed_ms=cached_resp.total_elapsed_ms,
                        detail={"layer": layer},
                    ),
                )
                return cached_resp

        # Embed Query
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
                    0,
                    TraceStep(
                        stage="cache_short_circuit",
                        elapsed_ms=cached_resp.total_elapsed_ms,
                        detail={"layer": layer},
                    ),
                )
                return cached_resp

        doc_in_degrees = self.meta_store.get_doc_in_degrees()

        # Stage 3 & 4: First-Pass Retrieval + Debiased Graph + RRF + Rerank + Temporal Intent Scoring
        ranked = self._retrieve_and_rank_once(
            user_query,
            query_vec,
            flags,
            trace,
            intent_res=intent_res,
            ref_date_str=ref_date_str,
            doc_in_degrees=doc_in_degrees,
        )
        top1_conf = max((c.rerank_raw_score for c in ranked[:2]), default=0.0)

        # Stage 5: Conflict-Aware CRAG State Machine — Zone 1 (Low-Confidence Rewrite) & Zone 2 (Refusal Guard)
        rewritten_query: Optional[str] = None
        triggered_crag = False

        if flags["crag_rewrite"] and top1_conf < self.low_conf_threshold:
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
                intent_res=intent_res,
                ref_date_str=ref_date_str,
                doc_in_degrees=doc_in_degrees,
                recall_multiplier=2,
                stage_prefix="crag_retry_",
                rerank_query=user_query,
            )
            retry_conf = max((c.rerank_raw_score for c in retry_ranked[:2]), default=0.0)
            if retry_conf > top1_conf:
                ranked = retry_ranked
                top1_conf = retry_conf

        top_k_cands = list(ranked[: flags["top_k"]])

        # Zone 2: Refusal Guard (Unanswerable / Near-OOD Abstention)
        if not top_k_cands or (flags["crag_refusal"] and top1_conf < self.refusal_threshold):
            refusal_ans = (
                "【无答案拒答保护】当前个人知识库中未检索到与该问题高置信度匹配的记录"
                f"（最高精排置信度 `{top1_conf:.3f}` < 拒答阈值 `{self.refusal_threshold}`）。"
                "为避免编造事实，系统已拦截幻觉生成；建议补充相关笔记或换用更具体的技术关键词重试。"
            )
            return QueryResponse(
                query=user_query,
                rewritten_query=rewritten_query,
                intent="refused",
                temporal_intent=intent_res.intent,
                temporal_alpha=intent_res.alpha,
                target_year=intent_res.target_year,
                answer=refusal_ans,
                confidence=round(top1_conf, 4),
                conflict_entropy=0.0,
                crag_state="REFUSED_UNANSWERABLE",
                recommended_llm_tier="standard",
                triggered_crag_retry=triggered_crag,
                refused=True,
                total_elapsed_ms=round((time.perf_counter() - t_start) * 1000, 2),
                candidates_trace=top_k_cands,
                pipeline_trace=trace,
            )

        # Stage 6: Explicit + Zero-Metadata Implicit Conflict Detection & Conflict Entropy H_conflict
        t_conf = time.perf_counter()
        pool_cands = ranked[: max(flags["top_k"], 10)]
        pool_vecs: Dict[str, List[float]] = {}
        if flags["implicit_conflict"] or flags["temporal"]:
            pool_vecs = self.index_manager.get_chunk_vectors([c.chunk_id for c in pool_cands])

        conflicts = (
            self.conflict_engine.detect_conflicts(
                top_k_cands,
                meta_store=self.meta_store,
                enable_implicit_conflict=flags["implicit_conflict"],
                allow_oracle_topic_lookup=flags["allow_oracle_topic_lookup"],
                chunk_vectors=pool_vecs,
                candidate_pool=pool_cands,
                enable_explicit_conflict=flags["temporal"],
            )
            if (flags["temporal"] or flags["implicit_conflict"])
            else []
        )

        # Surface paired conflict peer from retrieved shortlist (or meta_store ONLY if oracle lookup enabled)
        pool_by_cid = {c.chunk_id: c for c in pool_cands}
        existing_cids = {c.chunk_id for c in top_k_cands}
        for cf in conflicts:
            for peer_cid in (cf.newer_chunk_id, cf.older_chunk_id):
                if peer_cid not in existing_cids:
                    if peer_cid in pool_by_cid:
                        peer_cand = pool_by_cid[peer_cid]
                        if "temporal_conflict_peer" not in peer_cand.recall_channels:
                            peer_cand.recall_channels.append("temporal_conflict_peer")
                        top_k_cands.append(peer_cand)
                        existing_cids.add(peer_cid)
                    elif flags["allow_oracle_topic_lookup"]:
                        child_obj = self.meta_store.get_child_by_id(peer_cid)
                        if child_obj:
                            parent_obj = self.meta_store.get_parent_by_id(child_obj.parent_id)
                            deg_in = doc_in_degrees.get(child_obj.doc_id, 0)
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
                                    graph_in_degree=deg_in,
                                    graph_degree_bucket=classify_degree_bucket(deg_in),
                                    recall_channels=["temporal_conflict_peer"],
                                )
                            )
                            existing_cids.add(peer_cid)

        conflict_entropy = compute_conflict_entropy(top_k_cands, conflicts)

        # Resolve Conflict-Aware Three-Zone CRAG State & Dynamic Model Routing Tier
        if len(conflicts) > 0 or conflict_entropy >= self.conflict_entropy_threshold:
            crag_state = "CONFLICT_ARBITRATION"
            recommended_llm_tier = "flagship"
        elif triggered_crag:
            crag_state = "LOW_CONF_REWRITE"
            recommended_llm_tier = "standard"
        else:
            crag_state = "HIGH_CONF_DIRECT"
            recommended_llm_tier = "standard"

        trace.append(
            TraceStep(
                stage="temporal_conflict_check",
                elapsed_ms=round((time.perf_counter() - t_conf) * 1000, 2),
                detail={
                    "conflicts_detected": len(conflicts),
                    "implicit_conflicts": sum(1 for c in conflicts if c.conflict_type == "implicit"),
                    "explicit_conflicts": sum(1 for c in conflicts if c.conflict_type == "explicit"),
                    "conflict_entropy": conflict_entropy,
                    "crag_state": crag_state,
                    "recommended_llm_tier": recommended_llm_tier,
                },
            )
        )

        # Stage 7: Grounded Answer Generation & Honest ALCE-Style Citation Audit
        answer_text = ""
        raw_cited_ids: List[str] = []
        hallucinated_ids: List[str] = []
        verified_citation_ids: List[str] = []
        citation_precision = 0.0
        citation_recall = 0.0

        if not ov.skip_llm_generation:
            t_gen = time.perf_counter()
            # For historical queries, do not instruct the LLM to override past truth with latest version
            gen_conflicts = [] if intent_res.intent == "historical" else conflicts
            raw_answer = self.llm.generate_grounded_answer(user_query, top_k_cands, gen_conflicts)
            answer_text, audit = audit_citations(raw_answer, top_k_cands)
            raw_cited_ids = audit["raw_cited_ids"]
            hallucinated_ids = audit["hallucinated_citation_ids"]
            verified_citation_ids = audit["verified_citation_ids"]
            citation_precision = audit["citation_precision"]
            citation_recall = audit["citation_recall"]

            trace.append(
                TraceStep(
                    stage="llm_generation_and_citation_audit",
                    elapsed_ms=round((time.perf_counter() - t_gen) * 1000, 2),
                    detail={
                        "raw_citations": len(raw_cited_ids),
                        "verified_citations": len(verified_citation_ids),
                        "stripped_hallucinated_tags": len(hallucinated_ids),
                        "citation_precision": citation_precision,
                        "citation_recall": citation_recall,
                    },
                )
            )

        raw_cited_set = set(raw_cited_ids)
        verified_set = set(verified_citation_ids)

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
                raw_cited_in_answer=(c.chunk_id in raw_cited_set),
                verified_in_answer=(c.chunk_id in verified_set),
            )
            for c in top_k_cands
        ]

        resp = QueryResponse(
            query=user_query,
            rewritten_query=rewritten_query,
            intent="knowledge_qa",
            temporal_intent=intent_res.intent,
            temporal_alpha=intent_res.alpha,
            target_year=intent_res.target_year,
            answer=answer_text,
            confidence=round(top1_conf, 4),
            conflict_entropy=conflict_entropy,
            crag_state=crag_state,  # type: ignore[arg-type]
            recommended_llm_tier=recommended_llm_tier,  # type: ignore[arg-type]
            triggered_crag_retry=triggered_crag,
            refused=False,
            cache_hit=False,
            total_elapsed_ms=round((time.perf_counter() - t_start) * 1000, 2),
            raw_cited_ids=raw_cited_ids,
            hallucinated_citation_ids=hallucinated_ids,
            verified_citation_ids=verified_citation_ids,
            citation_precision=citation_precision,
            citation_recall=citation_recall,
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
