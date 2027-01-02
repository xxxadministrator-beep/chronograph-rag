from __future__ import annotations

import hashlib
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.indexing.hash_store import MetadataAndGraphStore, classify_degree_bucket
from src.indexing.hybrid_store import HybridIndexManager
from src.models.embedder import BaseEmbedder
from src.models.reranker import BaseReranker
from src.models.schema import ConflictAlert, RetrievalCandidate
from src.retrieval.cache import LayeredCacheManager
from src.retrieval.conflict import TemporalConflictEngine, compute_conflict_entropy
from src.retrieval.graph_debias import (
    DegreeDebiasedGraphExpander,
    compute_debiased_graph_score,
    degree_debias_denominator,
)
from src.retrieval.implicit_conflict import ImplicitConflictDetector
from src.retrieval.pipeline import ChronoGraphPipeline, PipelineOverrides, audit_citations
from src.retrieval.temporal_intent import TemporalIntentClassifier


# ---------------------------------------------------------------------------
# Deterministic test doubles (zero external API / Ollama dependency)
# ---------------------------------------------------------------------------

class ControlledEmbedder(BaseEmbedder):
    """Deterministic unit-norm embedder with optional text-substring -> vector overrides."""

    def __init__(self, dim: int = 32, fixed_map: Optional[Dict[str, List[float]]] = None) -> None:
        self.dim = dim
        self.fixed_map = fixed_map or {}
        self.embedded_calls = 0

    def _vec_for(self, text: str) -> List[float]:
        for key, vec in self.fixed_map.items():
            if key in text:
                arr = np.asarray(vec, dtype=np.float32)
                arr = arr / float(np.linalg.norm(arr))
                return arr.tolist()
        seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(self.dim).astype(np.float32)
        v = v / float(np.linalg.norm(v))
        return v.tolist()

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        out = []
        for t in texts:
            self.embedded_calls += 1
            out.append(self._vec_for(t))
        return out

    def embed_query(self, query: str) -> List[float]:
        self.embedded_calls += 1
        return self._vec_for(query)


class ProgrammableReranker(BaseReranker):
    """Controllable reranker returning deterministic scores per passage substring or pass index."""

    name = "programmable_test_reranker"

    def __init__(self, score_fn) -> None:
        self.score_fn = score_fn
        self.calls: List[str] = []

    def score_pairs(self, query: str, passages: List[str]) -> List[float]:
        self.calls.append(query)
        return [float(self.score_fn(query, p, len(self.calls))) for p in passages]


class StubLLM:
    """Offline controllable LLM stub for CRAG state machine & honest citation audit tests."""

    def __init__(
        self,
        answer_fn=None,
        rewrite_text: str = "rewritten_expanded_query",
    ) -> None:
        self.answer_fn = answer_fn
        self.rewrite_text = rewrite_text
        self.generate_calls = 0
        self.rewrite_calls = 0
        self.last_conflicts: List[ConflictAlert] = []

    def classify_intent(self, query: str) -> str:
        if query.strip().lower() in ("hi", "hello", "你好"):
            return "chitchat"
        return "knowledge_qa"

    def rewrite_query_for_crag(self, query: str, low_conf_titles: Optional[List[str]] = None) -> str:
        self.rewrite_calls += 1
        return self.rewrite_text

    def generate_grounded_answer(
        self,
        query: str,
        candidates: List[RetrievalCandidate],
        conflicts: List[ConflictAlert],
    ) -> str:
        self.generate_calls += 1
        self.last_conflicts = list(conflicts)
        if self.answer_fn is not None:
            return self.answer_fn(query, candidates, conflicts)
        return f"当前方案采用 Qdrant，超时时间为 4.5s [{candidates[0].chunk_id}]。"


def _make_isolated_cfg(tmp_path: Path, corpus_dir: Path, dim: int = 32) -> dict:
    cfg = load_config()
    cfg["storage"]["corpus_dir"] = str(corpus_dir)
    cfg["storage"]["qdrant_path"] = str(tmp_path / "qdrant")
    cfg["storage"]["sqlite_path"] = str(tmp_path / "meta.db")
    cfg["storage"]["bm25_path"] = str(tmp_path / "bm25.pkl")
    cfg["models"]["embedding_dim"] = dim
    return cfg


# ===========================================================================
# 1. Degree-Debiased Bidirectional Graph Expansion Math & Hub Suppression
# ===========================================================================

def test_degree_debias_denominator_math_invariants():
    # deg=0: NO ZeroDivisionError / NaN; equals 1.0 for every gamma >= 0
    for gamma in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0):
        d0 = degree_debias_denominator(0, gamma=gamma)
        assert math.isfinite(d0) and not math.isnan(d0)
        assert d0 == pytest.approx(1.0, rel=1e-9)

    # Negative deg clamps safely to 0 -> 1.0
    assert degree_debias_denominator(-5, gamma=1.0) == pytest.approx(1.0, rel=1e-9)

    # deg=1: MUST NOT amplify (denom > 1.0 for gamma > 0)
    d1 = degree_debias_denominator(1, gamma=1.0)
    assert d1 == pytest.approx(1.0 + math.log(2.0), rel=1e-9)
    assert d1 > 1.0

    # gamma=0 matches un-debiased scores identically across all degrees
    for deg in (0, 1, 2, 5, 10, 25, 100):
        s_gamma0 = compute_debiased_graph_score(
            edge_weight=0.92, deg_in=deg, cosine_sim=0.80, gamma=0.0,
            enable_degree_debiasing=True, enable_semantic_gate=True,
        )
        s_off = compute_debiased_graph_score(
            edge_weight=0.92, deg_in=deg, cosine_sim=0.80, gamma=1.5,
            enable_degree_debiasing=False, enable_semantic_gate=True,
        )
        assert s_gamma0 == pytest.approx(s_off, rel=1e-9)
        assert s_gamma0 == pytest.approx(0.92 * 0.80, rel=1e-9)

    # Monotonicity & strict hub down-ranking: equal edge weight & cosine sim -> hub (>10) < target (1-2)
    s_low_g1 = compute_debiased_graph_score(1.0, deg_in=1, cosine_sim=0.85, gamma=1.0)
    s_mid_g1 = compute_debiased_graph_score(1.0, deg_in=8, cosine_sim=0.85, gamma=1.0)
    s_hub_g1 = compute_debiased_graph_score(1.0, deg_in=20, cosine_sim=0.85, gamma=1.0)
    assert s_low_g1 > s_mid_g1 > s_hub_g1 > 0.0

    # Increasing gamma strictly widens low-degree vs hub preference ratio
    ratio_g05 = (
        compute_debiased_graph_score(1.0, deg_in=1, cosine_sim=0.85, gamma=0.5)
        / compute_debiased_graph_score(1.0, deg_in=20, cosine_sim=0.85, gamma=0.5)
    )
    ratio_g10 = s_low_g1 / s_hub_g1
    ratio_g20 = (
        compute_debiased_graph_score(1.0, deg_in=1, cosine_sim=0.85, gamma=2.0)
        / compute_debiased_graph_score(1.0, deg_in=20, cosine_sim=0.85, gamma=2.0)
    )
    assert 1.0 < ratio_g05 < ratio_g10 < ratio_g20

    # Bucket mapping sanity
    assert classify_degree_bucket(0) == "0"
    assert classify_degree_bucket(1) == "1-2"
    assert classify_degree_bucket(2) == "1-2"
    assert classify_degree_bucket(3) == "3-5"
    assert classify_degree_bucket(5) == "3-5"
    assert classify_degree_bucket(6) == "6-10"
    assert classify_degree_bucket(10) == "6-10"
    assert classify_degree_bucket(11) == ">10"


def test_degree_debiased_graph_expander_e2e_hub_suppression_and_zero_extra_embed_calls(tmp_path: Path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()

    # Seed note links to BOTH HubMOC (deg_in=14, >10) and SpecificTarget (deg_in=1, 1-2)
    (corpus / "seed_note.md").write_text(
        "---\ntitle: SeedNote\ndate: '2026-03-01'\ntopic: secret_topic_x\n---\n"
        "# Entry\nRefers to [[HubMOC]] and [[SpecificTarget]] for gateway tuning.\n",
        encoding="utf-8",
    )
    (corpus / "hub_moc.md").write_text(
        "---\ntitle: HubMOC\ndate: '2026-03-02'\n---\n"
        "# Index\nSHARED_SEMANTIC_VEC general architecture index overview.\n",
        encoding="utf-8",
    )
    (corpus / "specific_target.md").write_text(
        "---\ntitle: SpecificTarget\ndate: '2026-03-02'\n---\n"
        "# Specific Config\nSHARED_SEMANTIC_VEC exact parameter timeout=4.5s.\n",
        encoding="utf-8",
    )
    # Unlinked note sharing topic_key with SeedNote (to test allow_oracle_topic_lookup=False!)
    (corpus / "oracle_topic_peer.md").write_text(
        "---\ntitle: OracleTopicPeer\ndate: '2025-01-01'\ntopic: secret_topic_x\nstatus: deprecated\n---\n"
        "# Old Config\nSHARED_SEMANTIC_VEC legacy timeout=30s.\n",
        encoding="utf-8",
    )
    # Create 13 satellite docs linking to HubMOC so HubMOC has in-degree = 14 (>10)
    for i in range(13):
        (corpus / f"sat_{i:02d}.md").write_text(
            f"---\ntitle: Sat{i:02d}\ndate: '2026-02-01'\n---\n# Ref\nBack to [[HubMOC]].\n",
            encoding="utf-8",
        )

    dim = 32
    shared_vec = [1.0] + [0.0] * (dim - 1)
    embedder = ControlledEmbedder(
        dim=dim,
        fixed_map={
            "SHARED_SEMANTIC_VEC": shared_vec,
            "QUERY_MATCH": shared_vec,
        },
    )
    cfg = _make_isolated_cfg(tmp_path, corpus, dim=dim)
    meta_store = MetadataAndGraphStore(tmp_path / "meta.db")
    idx_mgr = HybridIndexManager(cfg, embedder, meta_store, LayeredCacheManager(enabled=False))

    try:
        idx_mgr.sync_corpus(corpus, use_llm_vision=False)

        doc_hashes = meta_store.get_all_doc_hashes()
        seed_id = doc_hashes["seed_note.md"][0]
        hub_id = doc_hashes["hub_moc.md"][0]
        target_id = doc_hashes["specific_target.md"][0]
        oracle_peer_id = doc_hashes["oracle_topic_peer.md"][0]

        in_degs = meta_store.get_doc_in_degrees()
        buckets = meta_store.get_doc_degree_buckets()
        assert in_degs[hub_id] == 14
        assert buckets[hub_id] == ">10"
        assert in_degs[target_id] == 1
        assert buckets[target_id] == "1-2"
        assert in_degs[oracle_peer_id] == 0
        assert buckets[oracle_peer_id] == "0"

        # Verify Qdrant get_chunk_vectors actually retrieves stored embeddings
        target_chunks = meta_store.get_children_by_doc_id(target_id)
        fetched_vecs = idx_mgr.get_chunk_vectors([c.chunk_id for c in target_chunks])
        assert len(fetched_vecs) == len(target_chunks)
        assert len(next(iter(fetched_vecs.values()))) == dim

        expander = DegreeDebiasedGraphExpander(meta_store, idx_mgr, default_gamma=1.0)
        q_vec = embedder.embed_query("QUERY_MATCH")
        calls_before_expand = embedder.embedded_calls

        # With debiasing ON (gamma=1.0): SpecificTarget MUST strictly outrank HubMOC
        hits_debiased = expander.expand(
            seed_doc_ids=[seed_id],
            query_vec=q_vec,
            max_neighbors=6,
            enable_degree_debiasing=True,
            debias_gamma=1.0,
            enable_semantic_graph_gate=True,
            allow_oracle_topic_lookup=False,
        )
        # Zero extra embedder calls during graph expansion!
        assert embedder.embedded_calls == calls_before_expand

        hit_by_doc = {h.chunk.doc_id: h for h in hits_debiased}
        assert target_id in hit_by_doc and hub_id in hit_by_doc
        # Zero topic_key leakage when allow_oracle_topic_lookup=False
        assert oracle_peer_id not in hit_by_doc

        assert hit_by_doc[target_id].semantic_sim == pytest.approx(1.0, abs=1e-3)
        assert hit_by_doc[hub_id].semantic_sim == pytest.approx(1.0, abs=1e-3)
        assert hit_by_doc[target_id].graph_score > hit_by_doc[hub_id].graph_score
        assert hits_debiased[0].chunk.doc_id == target_id

        # With gamma=0.0: equal edge weight & equal cosine sim -> identical graph_score
        hits_gamma0 = expander.expand(
            seed_doc_ids=[seed_id],
            query_vec=q_vec,
            max_neighbors=6,
            enable_degree_debiasing=True,
            debias_gamma=0.0,
            enable_semantic_graph_gate=True,
            allow_oracle_topic_lookup=False,
        )
        g0_by_doc = {h.chunk.doc_id: h for h in hits_gamma0}
        assert g0_by_doc[target_id].graph_score == pytest.approx(g0_by_doc[hub_id].graph_score, rel=1e-5)

        # With allow_oracle_topic_lookup=True: oracle_peer_id IS included
        hits_oracle = expander.expand(
            seed_doc_ids=[seed_id],
            query_vec=q_vec,
            max_neighbors=6,
            allow_oracle_topic_lookup=True,
        )
        assert oracle_peer_id in {h.chunk.doc_id for h in hits_oracle}
    finally:
        idx_mgr.qdrant.close()


# ===========================================================================
# 2. Temporal Intent Gating (Latest vs Historical vs Diachronic)
# ===========================================================================

def test_temporal_intent_classifier_multilingual():
    clf = TemporalIntentClassifier(mode="deterministic", reference_year=2026)

    # Latest queries
    for q in [
        "目前生产环境向量数据库采用什么方案？",
        "当前网关读取超时是多少？",
        "What vector database is currently used in production?",
        "What is the latest RPC timeout configuration?",
        "What is the current 1200 QPS rate limit on port 1024?",
    ]:
        res = clf.classify(q)
        assert res.intent == "latest", f"Expected latest for: {q}, got {res}"
        assert res.alpha == pytest.approx(1.0)
        assert res.target_year is None

    # Historical queries
    hist_cases = [
        ("2025年向量数据库选型用的是什么方案？", 2025),
        ("2025年Chroma的超时配置是多少？", 2025),
        ("2025版Chroma超时是多少？", 2025),
        ("2025旧版配置是什么？", 2025),
        ("2024 年第一代实现阶段，知识库文档语义向量化模型使用的是什么技术栈？当时实测的两个历史指标分别是多少？", 2024),
        ("为什么Chroma被弃用了？", None),
        ("为何Redlock被废弃？", None),
        ("为什么Chroma早期方案被弃用了？", None),
        ("What timeout did Chroma use in 2025?", 2025),
        ("What database was active in 2025?", 2025),
        ("What was the position of Ian Gibson (politician) from May 1997 to May 2001?", 2001),
        ("Who served as Home Secretary from 1791 to 1793?", 1793),
        ("Why was Chroma deprecated in the earlier architecture?", None),
        ("旧版网关限流采用的算法是什么？", None),
    ]
    for q, exp_year in hist_cases:
        res = clf.classify(q)
        assert res.intent == "historical", f"Expected historical for: {q}, got {res}"
        assert res.alpha == pytest.approx(0.0)
        if exp_year is not None:
            assert res.target_year == exp_year, f"Expected target_year={exp_year} for: {q}, got {res.target_year}"

    # Diachronic queries
    for q in [
        "对比2025年和2026年向量数据库架构的演进变化",
        "网关限流方案经历了哪些版本演进？",
        "Compare Chroma vs Qdrant across versions from 2025 to 2026",
        "How did the KV-cache quantization strategy evolve over time?",
    ]:
        res = clf.classify(q)
        assert res.intent == "diachronic", f"Expected diachronic for: {q}, got {res}"
        assert res.alpha == pytest.approx(0.3)


def test_temporal_intent_gating_scoring_formula_and_behavior():
    engine = TemporalConflictEngine(
        alpha=1.0,
        half_life_days=365.0,
        reference_date="2026-05-01",
        dep_penalty=0.55,
        historical_align_boost=0.12,
    )
    clf = TemporalIntentClassifier(mode="deterministic", reference_year=2026)

    def _pair():
        old_doc = RetrievalCandidate(
            chunk_id="chunk_aaaa111111",
            parent_id="p_old",
            doc_id="doc_old",
            doc_title="向量数据库初版选型记录-2025",
            child_content="2025年使用 Chroma 单机版，超时 30s。",
            parent_content="2025年使用 Chroma 单机版，超时 30s。",
            created_at="2025-02-12",
            topic_key="vector_db_engine",
            version_status="deprecated",
            rerank_raw_score=0.84,
        )
        new_doc = RetrievalCandidate(
            chunk_id="chunk_bbbb222222",
            parent_id="p_new",
            doc_id="doc_new",
            doc_title="向量检索引擎迁移Qdrant复盘-2026",
            child_content="2026年3月迁移切换至 Qdrant，超时 4.5s。",
            parent_content="2026年3月迁移切换至 Qdrant，超时 4.5s。",
            created_at="2026-03-18",
            topic_key="vector_db_engine",
            version_status="active",
            rerank_raw_score=0.80,
        )
        return [old_doc, new_doc]

    # (a) Latest query (alpha=1.0): suppresses deprecated 2025 doc -> 2026 doc ranks #1
    latest_intent = clf.classify("目前生产环境向量数据库使用什么引擎？")
    ranked_latest = engine.apply_temporal_scores(_pair(), enable_temporal=True, intent_result=latest_intent)
    assert ranked_latest[0].doc_id == "doc_new"
    # Verify exact mathematical formula
    old_after = next(c for c in ranked_latest if c.doc_id == "doc_old")
    days_old = (engine.ref_date - engine.ref_date.replace(year=2025, month=2, day=12)).days
    expected_mult_old = math.exp(-(math.log(2.0) / 365.0) * days_old) * 0.55
    assert old_after.temporal_multiplier == pytest.approx(expected_mult_old, abs=1e-3)
    assert old_after.final_score == pytest.approx(0.84 * expected_mult_old, abs=1e-3)

    # (b) Historical query (alpha=0.0): asking about 2025/Chroma MUST NOT penalize 2025 doc!
    hist_intent = clf.classify("2025年Chroma向量数据库的超时配置是多少？")
    assert hist_intent.intent == "historical" and hist_intent.alpha == 0.0 and hist_intent.target_year == 2025
    ranked_hist = engine.apply_temporal_scores(_pair(), enable_temporal=True, intent_result=hist_intent)
    assert ranked_hist[0].doc_id == "doc_old"
    old_hist = ranked_hist[0]
    new_hist = ranked_hist[1]
    assert old_hist.temporal_multiplier == pytest.approx(1.12, abs=1e-4)  # 1.0 * (1 + 0.12) alignment boost
    assert old_hist.final_score >= old_hist.rerank_raw_score  # NEVER penalized!
    assert new_hist.temporal_multiplier == pytest.approx(1.0, abs=1e-4)   # Neutral (no decay)

    # (c) Historical query without explicit year (e.g. "为什么Chroma被弃用") -> alpha=0.0, mult=1.0 for both
    hist_noyear = clf.classify("为什么Chroma被弃用了？")
    ranked_hist_ny = engine.apply_temporal_scores(_pair(), enable_temporal=True, intent_result=hist_noyear)
    assert all(c.temporal_multiplier == pytest.approx(1.0, abs=1e-4) for c in ranked_hist_ny)
    assert ranked_hist_ny[0].doc_id == "doc_old"  # Preserves raw relevance 0.84 > 0.80

    # (d) Diachronic query (alpha=0.3): preserves BOTH versions (old doc retains >= 0.70x raw score)
    dia_intent = clf.classify("对比2025年和2026年向量数据库方案的演进差异")
    ranked_dia = engine.apply_temporal_scores(_pair(), enable_temporal=True, intent_result=dia_intent)
    old_dia = next(c for c in ranked_dia if c.doc_id == "doc_old")
    new_dia = next(c for c in ranked_dia if c.doc_id == "doc_new")
    assert old_dia.temporal_multiplier > 0.70
    assert new_dia.temporal_multiplier > 0.90
    assert abs(new_dia.final_score - old_dia.final_score) < 0.20  # Both competitive for comparison!


# ===========================================================================
# 3. Zero-Metadata Implicit Conflict Detection & Zero Oracle Leakage
# ===========================================================================

def test_zero_metadata_implicit_conflict_detection_tp_and_tn():
    detector = ImplicitConflictDetector(min_day_gap=14, sim_threshold=0.62, theta_c=0.55)

    # Case 1 (CN, ZERO metadata, ZERO evolution verbs — pure numeric + entity conflict)
    c_old_cn = RetrievalCandidate(
        chunk_id="chunk_1111aaaa11",
        parent_id="p1",
        doc_id="doc_imp_old_cn",
        doc_title="核心检索服务配置笔记",
        child_content="当前使用 Chroma 单机模式，读取超时设置为 30s，连接池上限 64 个。",
        parent_content="当前使用 Chroma 单机模式，读取超时设置为 30s，连接池上限 64 个。",
        created_at="2025-02-10",
        topic_key="",
        version_status="active",
        rerank_raw_score=0.80,
    )
    c_new_cn = RetrievalCandidate(
        chunk_id="chunk_2222bbbb22",
        parent_id="p2",
        doc_id="doc_imp_new_cn",
        doc_title="核心检索服务配置记录",
        child_content="当前使用 Qdrant 集群模式，读取超时设置为 4.5s，连接池上限 256 个。",
        parent_content="当前使用 Qdrant 集群模式，读取超时设置为 4.5s，连接池上限 256 个。",
        created_at="2026-03-20",
        topic_key="",
        version_status="active",
        rerank_raw_score=0.85,
    )
    alerts_cn = detector.detect([c_old_cn, c_new_cn])
    assert len(alerts_cn) == 1
    assert alerts_cn[0].conflict_type == "implicit"
    assert alerts_cn[0].contradiction_prob >= 0.55
    assert alerts_cn[0].older_doc_title == "核心检索服务配置笔记"
    assert alerts_cn[0].newer_doc_title == "核心检索服务配置记录"
    assert alerts_cn[0].conflicting_claims != ""

    # Case 2 (EN, ZERO metadata, single numeric parameter divergence, no evolution verbs)
    c_old_en = RetrievalCandidate(
        chunk_id="chunk_3333cccc33",
        parent_id="p3",
        doc_id="doc_imp_old_en",
        doc_title="Gateway Timeout Configuration",
        child_content="The API gateway read_timeout is configured to 30s with FP16 inference.",
        parent_content="The API gateway read_timeout is configured to 30s with FP16 inference.",
        created_at="2025-01-15",
        topic_key="",
        version_status="active",
        rerank_raw_score=0.78,
    )
    c_new_en = RetrievalCandidate(
        chunk_id="chunk_4444dddd44",
        parent_id="p4",
        doc_id="doc_imp_new_en",
        doc_title="Gateway Timeout Settings",
        child_content="The API gateway read_timeout is configured to 4.5s with FP8 inference.",
        parent_content="The API gateway read_timeout is configured to 4.5s with FP8 inference.",
        created_at="2026-02-20",
        topic_key="",
        version_status="active",
        rerank_raw_score=0.82,
    )
    alerts_en = detector.detect([c_old_en, c_new_en])
    assert len(alerts_en) == 1
    assert alerts_en[0].conflict_type == "implicit"
    assert alerts_en[0].contradiction_prob >= 0.55

    # Case 2b (CN, ZERO metadata, standalone polarity flip 开启 vs 关闭 with no numeric diff)
    c_pol_old = RetrievalCandidate(
        chunk_id="chunk_4455aaaa11",
        parent_id="p4a",
        doc_id="doc_pol_old",
        doc_title="gRPC压缩策略配置",
        child_content="微服务内部通信默认开启 gRPC 压缩传输。",
        parent_content="微服务内部通信默认开启 gRPC 压缩传输。",
        created_at="2025-03-01",
        topic_key="",
        version_status="active",
        rerank_raw_score=0.80,
    )
    c_pol_new = RetrievalCandidate(
        chunk_id="chunk_4455bbbb22",
        parent_id="p4b",
        doc_id="doc_pol_new",
        doc_title="gRPC压缩策略记录",
        child_content="微服务内部通信默认关闭 gRPC 压缩传输。",
        parent_content="微服务内部通信默认关闭 gRPC 压缩传输。",
        created_at="2026-03-01",
        topic_key="",
        version_status="active",
        rerank_raw_score=0.82,
    )
    alerts_pol = detector.detect([c_pol_old, c_pol_new])
    assert len(alerts_pol) == 1
    assert alerts_pol[0].conflict_type == "implicit"
    assert alerts_pol[0].contradiction_prob >= 0.55

    # Case 2c (CN Markdown backticks + bold + Chinese assignment verbs, zero metadata)
    c_md_old = RetrievalCandidate(
        chunk_id="chunk_4466aaaa11",
        parent_id="p4c",
        doc_id="doc_md_old",
        doc_title="用户隐私字段Vault加密初版规范",
        child_content="- `kms_rotate_days` = **365天**\n- `kms_cache_entries` = **1000**",
        parent_content="- `kms_rotate_days` = **365天**\n- `kms_cache_entries` = **1000**",
        created_at="2024-06-01",
        topic_key="",
        version_status="active",
        rerank_raw_score=0.80,
    )
    c_md_new = RetrievalCandidate(
        chunk_id="chunk_4466bbbb22",
        parent_id="p4d",
        doc_id="doc_md_new",
        doc_title="合规审计后Vault Transit对称加密升级记录",
        child_content="- `kms_rotate_days` 统一变更为 **90天**\n- `kms_cache_entries` 同步切换为 **16384**",
        parent_content="- `kms_rotate_days` 统一变更为 **90天**\n- `kms_cache_entries` 同步切换为 **16384**",
        created_at="2026-02-15",
        topic_key="",
        version_status="active",
        rerank_raw_score=0.84,
    )
    alerts_md = detector.detect([c_md_old, c_md_new])
    assert len(alerts_md) == 1
    assert alerts_md[0].conflict_type == "implicit"
    assert alerts_md[0].contradiction_prob >= 0.55

    # Case 3 (True Negative — identical parameter values across dates -> NO false positive)
    c_same_1 = RetrievalCandidate(
        chunk_id="chunk_5555eeee55",
        parent_id="p5",
        doc_id="doc_same_1",
        doc_title="网关超时配置笔记",
        child_content="网关读取超时配置为 800ms，连接池上限 128 个。",
        parent_content="网关读取超时配置为 800ms，连接池上限 128 个。",
        created_at="2025-01-10",
        topic_key="",
        version_status="active",
        rerank_raw_score=0.80,
    )
    c_same_2 = RetrievalCandidate(
        chunk_id="chunk_6666ffff66",
        parent_id="p6",
        doc_id="doc_same_2",
        doc_title="网关超时巡检记录",
        child_content="网关读取超时保持 800ms，连接池上限 128 个，新增指标面板。",
        parent_content="网关读取超时保持 800ms，连接池上限 128 个，新增指标面板。",
        created_at="2026-02-10",
        topic_key="",
        version_status="active",
        rerank_raw_score=0.80,
    )
    assert detector.detect([c_same_1, c_same_2]) == []

    # Case 4 (True Negative — disjoint sibling services "订单网关" vs "支付网关" -> NO false positive)
    c_order = RetrievalCandidate(
        chunk_id="chunk_7777aaaa77",
        parent_id="p7",
        doc_id="doc_order_gw",
        doc_title="订单网关限流配置",
        child_content="订单网关限流速率上限为 5000 qps。",
        parent_content="订单网关限流速率上限为 5000 qps。",
        created_at="2025-03-01",
        topic_key="",
        version_status="active",
        rerank_raw_score=0.80,
    )
    c_payment = RetrievalCandidate(
        chunk_id="chunk_8888bbbb88",
        parent_id="p8",
        doc_id="doc_pay_gw",
        doc_title="支付网关限流配置",
        child_content="支付网关限流速率上限为 1200 qps。",
        parent_content="支付网关限流速率上限为 1200 qps。",
        created_at="2026-03-01",
        topic_key="",
        version_status="active",
        rerank_raw_score=0.80,
    )
    assert detector.detect([c_order, c_payment]) == []


def test_allow_oracle_topic_lookup_false_prevents_metadata_leakage(tmp_path: Path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "old_secret.md").write_text(
        "---\ntitle: OldSecret\ndate: '2025-01-10'\ntopic: secret_db_cluster\nstatus: deprecated\n---\n"
        "# Config\nChroma timeout 30s.\n",
        encoding="utf-8",
    )
    (corpus / "new_secret.md").write_text(
        "---\ntitle: NewSecret\ndate: '2026-03-10'\ntopic: secret_db_cluster\nstatus: active\n---\n"
        "# Config\nMigrated to Qdrant timeout 4.5s.\n",
        encoding="utf-8",
    )

    cfg = _make_isolated_cfg(tmp_path, corpus, dim=32)
    meta_store = MetadataAndGraphStore(tmp_path / "meta.db")
    idx_mgr = HybridIndexManager(cfg, ControlledEmbedder(dim=32), meta_store, LayeredCacheManager(enabled=False))
    try:
        idx_mgr.sync_corpus(corpus, use_llm_vision=False)
        old_doc_id = meta_store.get_all_doc_hashes()["old_secret.md"][0]
        old_ch = meta_store.get_children_by_doc_id(old_doc_id)[0]

        only_old_cand = RetrievalCandidate(
            chunk_id=old_ch.chunk_id,
            parent_id=old_ch.parent_id,
            doc_id=old_ch.doc_id,
            doc_title=old_ch.doc_title,
            child_content=old_ch.content,
            parent_content=old_ch.content,
            created_at=old_ch.created_at,
            topic_key=old_ch.topic_key,
            version_status=old_ch.version_status,
            rerank_raw_score=0.85,
        )

        engine = TemporalConflictEngine()
        # With allow_oracle_topic_lookup=False: MUST NOT peek into SQLite for NewSecret!
        alerts_no_oracle = engine.detect_conflicts(
            [only_old_cand],
            meta_store=meta_store,
            enable_implicit_conflict=True,
            allow_oracle_topic_lookup=False,
        )
        assert alerts_no_oracle == []

        # With allow_oracle_topic_lookup=True: DOES retrieve NewSecret via SQLite topic_key
        alerts_oracle = engine.detect_conflicts(
            [only_old_cand],
            meta_store=meta_store,
            enable_implicit_conflict=True,
            allow_oracle_topic_lookup=True,
        )
        assert len(alerts_oracle) == 1
        assert alerts_oracle[0].conflict_type == "explicit"
        assert alerts_oracle[0].newer_doc_title == "NewSecret"
    finally:
        idx_mgr.qdrant.close()


# ===========================================================================
# 4. Conflict-Aware CRAG State Machine & Dynamic Flagship Routing
# ===========================================================================

def test_crag_four_state_machine_and_flagship_routing(tmp_path: Path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()

    # Clean non-conflicting doc
    (corpus / "clean_doc.md").write_text(
        "---\ntitle: CleanServiceGuide\ndate: '2026-04-01'\n---\n"
        "# Healthcheck\nCleanServiceGuide runs health checks on port 9091 with interval 10s.\n",
        encoding="utf-8",
    )
    # Zero-metadata implicit conflict pair (topic="", status="active")
    (corpus / "imp_old.md").write_text(
        "---\ntitle: VectorEngineConfigV1\ndate: '2025-02-01'\n---\n"
        "# Settings\nVectorEngine uses Chroma standalone with timeout 30s and pool_size 64.\n",
        encoding="utf-8",
    )
    (corpus / "imp_new.md").write_text(
        "---\ntitle: VectorEngineConfigV2\ndate: '2026-03-15'\n---\n"
        "# Settings\nVectorEngine uses Qdrant cluster with timeout 4.5s and pool_size 256.\n",
        encoding="utf-8",
    )

    dim = 32
    vec_clean = [1.0, 0.0] + [0.0] * (dim - 2)
    vec_conf = [0.0, 1.0] + [0.0] * (dim - 2)
    embedder = ControlledEmbedder(
        dim=dim,
        fixed_map={
            "CleanServiceGuide": vec_clean,
            "QUERY_CLEAN": vec_clean,
            "QUERY_REWRITE_TARGET": vec_clean,
            "VectorEngine": vec_conf,
            "QUERY_CONFLICT": vec_conf,
        },
    )
    cfg = _make_isolated_cfg(tmp_path, corpus, dim=dim)
    meta_store = MetadataAndGraphStore(tmp_path / "meta.db")
    cache_mgr = LayeredCacheManager(enabled=True)
    idx_mgr = HybridIndexManager(cfg, embedder, meta_store, cache_mgr)

    try:
        idx_mgr.sync_corpus(corpus, use_llm_vision=False)

        # State 1: HIGH_CONF_DIRECT (high confidence, no conflicts -> standard tier)
        reranker_direct = ProgrammableReranker(
            lambda q, p, call_i: 0.88 if "CleanServiceGuide" in p else 0.05
        )
        llm_direct = StubLLM()
        pipe_direct = ChronoGraphPipeline(cfg, embedder, reranker_direct, llm_direct, meta_store, idx_mgr, cache_mgr)
        resp_direct = pipe_direct.query(
            "QUERY_CLEAN CleanServiceGuide healthcheck port",
            overrides=PipelineOverrides(use_cache=False, top_k=2),
        )
        assert resp_direct.crag_state == "HIGH_CONF_DIRECT"
        assert resp_direct.recommended_llm_tier == "standard"
        assert resp_direct.triggered_crag_retry is False
        assert resp_direct.refused is False
        assert resp_direct.conflict_entropy == 0.0
        assert resp_direct.conflicts == []

        # State 2: CONFLICT_ARBITRATION (zero-metadata implicit conflict -> flagship tier + H_conflict > 0)
        reranker_conflict = ProgrammableReranker(
            lambda q, p, call_i: 0.86 if "VectorEngineConfig" in p else 0.05
        )
        llm_conflict = StubLLM()
        pipe_conflict = ChronoGraphPipeline(cfg, embedder, reranker_conflict, llm_conflict, meta_store, idx_mgr, cache_mgr)
        resp_conflict = pipe_conflict.query(
            "QUERY_CONFLICT VectorEngine timeout configuration",
            overrides=PipelineOverrides(use_cache=False, top_k=3, allow_oracle_topic_lookup=False),
        )
        assert resp_conflict.crag_state == "CONFLICT_ARBITRATION"
        assert resp_conflict.recommended_llm_tier == "flagship"
        assert resp_conflict.conflict_entropy > 0.0
        assert 0.0 <= resp_conflict.conflict_entropy <= 1.0
        assert any(a.conflict_type == "implicit" for a in resp_conflict.conflicts)
        assert resp_conflict.refused is False

        # State 3: LOW_CONF_REWRITE (pass 1 < 0.25 -> rewrite -> pass 2 recovers >= 0.25, no conflict -> standard)
        reranker_rewrite = ProgrammableReranker(
            lambda q, p, call_i: (0.14 if call_i == 1 else (0.76 if "CleanServiceGuide" in p else 0.05))
        )
        llm_rewrite = StubLLM(rewrite_text="QUERY_REWRITE_TARGET CleanServiceGuide healthcheck port 9091")
        pipe_rewrite = ChronoGraphPipeline(cfg, embedder, reranker_rewrite, llm_rewrite, meta_store, idx_mgr, cache_mgr)
        resp_rewrite = pipe_rewrite.query(
            "obscure abbreviation hchk",
            overrides=PipelineOverrides(use_cache=False, top_k=2),
        )
        assert resp_rewrite.crag_state == "LOW_CONF_REWRITE"
        assert resp_rewrite.recommended_llm_tier == "standard"
        assert resp_rewrite.triggered_crag_retry is True
        assert resp_rewrite.rewritten_query == "QUERY_REWRITE_TARGET CleanServiceGuide healthcheck port 9091"
        assert llm_rewrite.rewrite_calls == 1
        assert resp_rewrite.refused is False

        # State 4: REFUSED_UNANSWERABLE (both passes < 0.08 -> refusal, LLM generate NOT called)
        reranker_refuse = ProgrammableReranker(lambda q, p, call_i: 0.02)
        llm_refuse = StubLLM(rewrite_text="still missing topic")
        pipe_refuse = ChronoGraphPipeline(cfg, embedder, reranker_refuse, llm_refuse, meta_store, idx_mgr, cache_mgr)
        resp_refuse = pipe_refuse.query(
            "What is the Kafka partition rebalance backoff in cluster Z?",
            overrides=PipelineOverrides(use_cache=False, top_k=2),
        )
        assert resp_refuse.crag_state == "REFUSED_UNANSWERABLE"
        assert resp_refuse.refused is True
        assert resp_refuse.intent == "refused"
        assert resp_refuse.recommended_llm_tier == "standard"
        assert llm_refuse.generate_calls == 0

        # Verify compute_conflict_entropy returns 0.0 on empty / non-conflicting evidence
        assert compute_conflict_entropy([], []) == 0.0
    finally:
        idx_mgr.qdrant.close()


# ===========================================================================
# 5. Honest Citation Audit (Zero Fake Injection + Hallucination Stripping)
# ===========================================================================

def test_honest_citation_audit_no_fake_injection_and_hallucination_stripping():
    c1 = RetrievalCandidate(
        chunk_id="chunk_a1b2c3d4e5",
        parent_id="p1",
        doc_id="d1",
        doc_title="向量检索引擎迁移Qdrant复盘-2026",
        child_content="生产环境采用 Qdrant 集群，读取超时收紧至 4.5s。",
        parent_content="生产环境采用 Qdrant 集群，读取超时收紧至 4.5s，P99 延迟 18ms。",
        created_at="2026-03-18",
        rerank_raw_score=0.90,
        final_score=0.90,
    )
    c2 = RetrievalCandidate(
        chunk_id="chunk_f0e1d2c3b4",
        parent_id="p2",
        doc_id="d2",
        doc_title="Raft元数据集群脑裂排障实录",
        child_content="Raft 集群心跳间隔为 250ms，选举超时为 1500ms。",
        parent_content="Raft 集群心跳间隔为 250ms，选举超时为 1500ms。",
        created_at="2026-03-10",
        rerank_raw_score=0.50,
        final_score=0.50,
    )

    # (a) LLM omits ALL citations -> 0% raw citation rate, NO fake auto-injection!
    ans_no_cite = "目前生产环境采用 Qdrant 集群，读取超时为 4.5s。"
    cleaned_0, audit_0 = audit_citations(ans_no_cite, [c1, c2])
    assert audit_0["raw_cited_ids"] == []
    assert audit_0["verified_citation_ids"] == []
    assert audit_0["hallucinated_citation_ids"] == []
    assert audit_0["citation_precision"] == 0.0
    assert audit_0["citation_recall"] == 0.0
    assert "chunk_a1b2c3d4e5" not in cleaned_0  # ZERO fake auto-injected citation!
    assert "主要依据来源" not in cleaned_0

    # (b) LLM hallucinates fake chunk IDs alongside one valid supporting ID -> fake stripped, precision=0.5
    ans_mixed = "目前生产环境采用 Qdrant 集群，读取超时为 4.5s [chunk_a1b2c3d4e5] [chunk_deadbeef00]。"
    cleaned_m, audit_m = audit_citations(ans_mixed, [c1, c2])
    assert "chunk_deadbeef00" in audit_m["hallucinated_citation_ids"]
    assert "[chunk_deadbeef00]" not in cleaned_m
    assert audit_m["verified_citation_ids"] == ["chunk_a1b2c3d4e5"]
    assert audit_m["citation_precision"] == pytest.approx(0.5)
    assert audit_m["citation_recall"] == pytest.approx(1.0)

    # (c) LLM cites a REAL chunk_id whose content does NOT support the claim -> NOT verified!
    ans_wrong_chunk = "目前生产环境采用 Qdrant 集群，读取超时为 4.5s [chunk_f0e1d2c3b4]。"
    _, audit_w = audit_citations(ans_wrong_chunk, [c1, c2])
    assert audit_w["raw_cited_ids"] == ["chunk_f0e1d2c3b4"]
    assert audit_w["hallucinated_citation_ids"] == []
    assert audit_w["verified_citation_ids"] == []
    assert audit_w["citation_precision"] == 0.0
    assert audit_w["citation_recall"] == 0.0

    # (d) LLM cites valid supporting chunks on every factual sentence -> precision=1.0, recall=1.0
    ans_good = (
        "生产环境采用 Qdrant 集群，读取超时收紧至 4.5s [chunk_a1b2c3d4e5]。"
        "Raft 集群心跳间隔为 250ms，选举超时为 1500ms [chunk_f0e1d2c3b4]。"
    )
    _, audit_g = audit_citations(ans_good, [c1, c2])
    assert audit_g["hallucinated_citation_ids"] == []
    assert set(audit_g["verified_citation_ids"]) == {"chunk_a1b2c3d4e5", "chunk_f0e1d2c3b4"}
    assert audit_g["citation_precision"] == pytest.approx(1.0)
    assert audit_g["citation_recall"] == pytest.approx(1.0)


def test_pipeline_honest_citation_end_to_end_when_llm_omits_citations(tmp_path: Path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "note.md").write_text(
        "---\ntitle: QdrantNote\ndate: '2026-04-01'\n---\n"
        "# Config\nProduction Qdrant timeout is 4.5s with P99 latency 18ms.\n",
        encoding="utf-8",
    )
    cfg = _make_isolated_cfg(tmp_path, corpus, dim=32)
    embedder = ControlledEmbedder(dim=32)
    meta_store = MetadataAndGraphStore(tmp_path / "meta.db")
    idx_mgr = HybridIndexManager(cfg, embedder, meta_store, LayeredCacheManager(enabled=False))

    try:
        idx_mgr.sync_corpus(corpus, use_llm_vision=False)
        reranker = ProgrammableReranker(lambda q, p, i: 0.90)
        # LLM deliberately omits citations AND inserts one hallucinated chunk tag
        llm = StubLLM(
            answer_fn=lambda q, cands, confs: "Production Qdrant timeout is 4.5s [chunk_bad0000000]."
        )
        pipe = ChronoGraphPipeline(cfg, embedder, reranker, llm, meta_store, idx_mgr, LayeredCacheManager(enabled=False))
        resp = pipe.query("Qdrant timeout", overrides=PipelineOverrides(use_cache=False))

        assert resp.hallucinated_citation_ids == ["chunk_bad0000000"]
        assert "[chunk_bad0000000]" not in resp.answer
        assert resp.verified_citation_ids == []
        assert resp.citation_precision == 0.0
        assert resp.citation_recall == 0.0
        assert all(not ci.verified_in_answer for ci in resp.citations)
        assert all(not ci.raw_cited_in_answer for ci in resp.citations)
    finally:
        idx_mgr.qdrant.close()


# ===========================================================================
# 6. FastAPI Workbench API Backward Compatibility & ChronoDebias v2 Endpoints
# ===========================================================================

def test_fastapi_chronodebias_endpoints_and_legacy_compat(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient
    import src.api.app as api_app

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "v1_chroma.md").write_text(
        "---\ntitle: VectorConfig2025\ndate: '2025-02-10'\n---\n"
        "# Config\nVectorEngine uses Chroma standalone with timeout 30s.\n",
        encoding="utf-8",
    )
    (corpus / "v2_qdrant.md").write_text(
        "---\ntitle: VectorConfig2026\ndate: '2026-03-18'\n---\n"
        "# Config\nVectorEngine uses Qdrant cluster with timeout 4.5s. See [[VectorConfig2025]].\n",
        encoding="utf-8",
    )

    dim = 32
    shared = [1.0] + [0.0] * (dim - 1)
    embedder = ControlledEmbedder(dim=dim, fixed_map={"VectorEngine": shared, "timeout": shared, "Chroma": shared})
    cfg = _make_isolated_cfg(tmp_path, corpus, dim=dim)
    meta_store = MetadataAndGraphStore(tmp_path / "meta.db")
    cache_mgr = LayeredCacheManager(enabled=True)
    idx_mgr = HybridIndexManager(cfg, embedder, meta_store, cache_mgr)
    idx_mgr.sync_corpus(corpus, use_llm_vision=False)

    reranker = ProgrammableReranker(lambda q, p, i: 0.86)
    llm = StubLLM(answer_fn=lambda q, cands, confs: f"VectorEngine uses Qdrant with timeout 4.5s [{cands[0].chunk_id}].")
    pipeline = ChronoGraphPipeline(cfg, embedder, reranker, llm, meta_store, idx_mgr, cache_mgr)

    monkeypatch.setattr(
        api_app,
        "get_system",
        lambda: {
            "cfg": cfg,
            "embedder": embedder,
            "reranker": reranker,
            "llm": llm,
            "meta_store": meta_store,
            "cache_mgr": cache_mgr,
            "index_mgr": idx_mgr,
            "pipeline": pipeline,
        },
    )

    try:
        client = TestClient(api_app.app)

        # 1. Root HTML contains ChronoDebias controls
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "slGamma" in r_html.text and "tgDegreeDebias" in r_html.text and "tgImplicitConflict" in r_html.text

        # 2. /api/graph & /api/stats expose degree_bucket_distribution & hub telemetry
        r_graph = client.get("/api/graph")
        assert r_graph.status_code == 200
        g_json = r_graph.json()
        assert "degree_bucket_distribution" in g_json
        assert "hub_docs" in g_json
        assert g_json["max_doc_date"] == "2026-03-18"

        r_stats = client.get("/api/stats")
        assert r_stats.status_code == 200
        s_json = r_stats.json()
        assert s_json["project"] == "ChronoDebias"
        assert "degree_bucket_distribution" in s_json
        assert s_json["retrieval_defaults"]["debias_gamma"] == pytest.approx(1.0)

        # 3. Legacy v1 /api/query payload works without breaking
        r_legacy = client.post(
            "/api/query",
            json={
                "query": "VectorEngine timeout",
                "enable_hybrid_bm25": True,
                "enable_graph_expansion": True,
                "enable_crag_fallback": True,
                "use_cache": False,
                "skip_llm_generation": True,
            },
        )
        assert r_legacy.status_code == 200
        leg = r_legacy.json()
        assert leg["crag_state"] in ("HIGH_CONF_DIRECT", "CONFLICT_ARBITRATION", "LOW_CONF_REWRITE", "REFUSED_UNANSWERABLE")

        # 4. ChronoDebias v2 /api/query with explicit gamma, temporal intent & zero-metadata implicit conflict
        r_v2 = client.post(
            "/api/query",
            json={
                "query": "目前 VectorEngine timeout 配置是多少？",
                "enable_degree_debiasing": True,
                "debias_gamma": 1.25,
                "enable_semantic_graph_gate": True,
                "enable_temporal_intent_gate": True,
                "enable_implicit_conflict": True,
                "enable_crag_rewrite": True,
                "enable_crag_refusal": True,
                "use_cache": False,
            },
        )
        assert r_v2.status_code == 200
        v2 = r_v2.json()
        assert v2["temporal_intent"] == "latest"
        assert v2["temporal_alpha"] == pytest.approx(1.0)
        assert v2["crag_state"] == "CONFLICT_ARBITRATION"
        assert v2["recommended_llm_tier"] == "flagship"
        assert any(cf["conflict_type"] == "implicit" for cf in v2["conflicts"])
        assert "citation_precision" in v2 and "citation_recall" in v2

        # 5. Historical query via /api/query sets alpha=0.0 and target_year=2025
        r_hist = client.post(
            "/api/query",
            json={
                "query": "2025年 Chroma 的 timeout 配置是多少？",
                "enable_temporal_intent_gate": True,
                "use_cache": False,
                "skip_llm_generation": True,
            },
        )
        assert r_hist.status_code == 200
        h_json = r_hist.json()
        assert h_json["temporal_intent"] == "historical"
        assert h_json["temporal_alpha"] == pytest.approx(0.0)
        assert h_json["target_year"] == 2025
    finally:
        idx_mgr.qdrant.close()
