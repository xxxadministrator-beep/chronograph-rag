from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.indexing.hash_store import MetadataAndGraphStore
from src.indexing.hybrid_store import HybridIndexManager
from src.models.embedder import BaseEmbedder
from src.models.schema import QueryResponse, RetrievalCandidate
from src.models.vision import ImageTriageRouter
from src.retrieval.cache import LayeredCacheManager
from src.retrieval.conflict import TemporalConflictEngine


class DeterministicHashEmbedder(BaseEmbedder):
    """Fast deterministic 64-dim unit-norm embedder for isolated unit tests of Hash Diff & Cache Invalidation."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.embedded_calls = 0

    def embed_texts(self, texts):
        import hashlib
        import numpy as np

        vecs = []
        for t in texts:
            self.embedded_calls += 1
            seed = int(hashlib.sha256(t.encode("utf-8")).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed)
            v = rng.standard_normal(self.dim).astype(np.float32)
            v = v / float(np.linalg.norm(v))
            vecs.append(v.tolist())
        return vecs


def test_image_triage_router_real_pixels():
    cfg = load_config()
    assets = PROJECT_ROOT / "data" / "corpus" / "assets"
    router = ImageTriageRouter(cfg)

    r_small = router.process_image(assets / "badge_icon_64.png", "d1", "/api/images/badge_icon_64.png", use_llm_synthesis=False)
    assert r_small.route == "filtered_small"

    r_banner = router.process_image(assets / "section_divider_banner.png", "d1", "/api/images/section_divider_banner.png", use_llm_synthesis=False)
    assert r_banner.route == "filtered_aspect"

    r_ocr = router.process_image(assets / "err_raft_lease_terminal.png", "d1", "/api/images/err_raft_lease_terminal.png", use_llm_synthesis=False)
    assert r_ocr.route == "ocr_text"
    assert "4091" in r_ocr.ocr_text
    assert "487" in r_ocr.ocr_text

    r_vlm = router.process_image(assets / "vlm_routing_benchmark_chart.png", "d1", "/api/images/vlm_routing_benchmark_chart.png", use_llm_synthesis=False)
    assert r_vlm.route == "vlm_chart"
    assert "3.8" in r_vlm.ocr_text or "88.7" in r_vlm.ocr_text


def test_two_level_hash_incremental_diff_and_zero_stale_cache(tmp_path: Path):
    cfg = load_config()
    corpus_tmp = tmp_path / "corpus"
    corpus_tmp.mkdir()

    cfg["storage"]["corpus_dir"] = str(corpus_tmp)
    cfg["storage"]["qdrant_path"] = str(tmp_path / "qdrant")
    cfg["storage"]["sqlite_path"] = str(tmp_path / "meta.db")
    cfg["storage"]["bm25_path"] = str(tmp_path / "bm25.pkl")
    cfg["models"]["embedding_dim"] = 64

    doc_a = corpus_tmp / "note_a.md"
    doc_b = corpus_tmp / "note_b.md"

    doc_a.write_text(
        "---\ntitle: NoteA\ndate: '2026-03-01'\n---\n"
        "# 第一节 缓存配置\n连接池初始上限设置为 128 个连接。\n\n"
        "# 第二节 超时策略\n读取超时时间固定为 2500ms，支持自动退避。\n\n"
        "# 第三节 监控告警\n错误率超过 0.5% 时触发飞书告警通知 [[NoteB]]。\n",
        encoding="utf-8",
    )
    doc_b.write_text(
        "---\ntitle: NoteB\ndate: '2026-03-02'\n---\n"
        "# 飞书告警值班表\n核心网关值班响应 SLA 为 5 分钟内接手。\n",
        encoding="utf-8",
    )

    embedder = DeterministicHashEmbedder(dim=64)
    meta_store = MetadataAndGraphStore(tmp_path / "meta.db")
    cache_mgr = LayeredCacheManager(enabled=True)
    idx_mgr = HybridIndexManager(cfg, embedder, meta_store, cache_mgr)

    # 1. Initial Full Sync
    rep1 = idx_mgr.sync_corpus(corpus_tmp, use_llm_vision=False)
    assert rep1.added_docs == 2
    assert rep1.recomputed_chunks >= 4
    initial_calls = embedder.embedded_calls

    # Populate cache tied to doc_a
    doc_a_id = meta_store.get_all_doc_hashes()["note_a.md"][0]
    dummy_resp = QueryResponse(
        query="超时时间是多少",
        answer="2500ms",
        confidence=0.9,
        total_elapsed_ms=10.0,
    )
    q_vec = embedder.embed_query("超时时间是多少")
    cache_mgr.put("超时时间是多少", "sig1", dummy_resp, doc_ids={doc_a_id}, query_vec=q_vec)
    hit_before, layer = cache_mgr.get("超时时间是多少", "sig1", query_vec=q_vec)
    assert hit_before is not None and layer == "L1_Exact_Hash"

    # 2. Unchanged Sync -> 0 embedding calls
    calls_before_noop = embedder.embedded_calls
    rep2 = idx_mgr.sync_corpus(corpus_tmp, use_llm_synthesis=False) if False else idx_mgr.sync_corpus(corpus_tmp, use_llm_vision=False)
    assert rep2.unchanged_docs == 2
    assert rep2.recomputed_chunks == 0
    assert embedder.embedded_calls == calls_before_noop

    # 3. Edit ONLY Section 2 of NoteA (Sections 1 & 3 stay identical!)
    doc_a.write_text(
        "---\ntitle: NoteA\ndate: '2026-03-01'\n---\n"
        "# 第一节 缓存配置\n连接池初始上限设置为 128 个连接。\n\n"
        "# 第二节 超时策略\n读取超时时间已收紧至 800ms，支持自动退避。\n\n"
        "# 第三节 监控告警\n错误率超过 0.5% 时触发飞书告警通知 [[NoteB]]。\n",
        encoding="utf-8",
    )
    rep3 = idx_mgr.sync_corpus(corpus_tmp, use_llm_vision=False)
    assert rep3.modified_docs == 1
    assert rep3.reused_chunks >= 2          # Unchanged sections 1 & 3 reused 100% without re-embedding!
    assert rep3.recomputed_chunks == 1      # ONLY section 2 re-embedded!
    assert rep3.invalidated_cache_keys == 1 # Reverse-index invalidated cached QA!

    # Verify ZERO stale read from cache
    hit_after, _ = cache_mgr.get("超时时间是多少", "sig1", query_vec=q_vec)
    assert hit_after is None

    # 4. Verify Bidirectional 1-Hop WikiLink Expansion (NoteA <-> NoteB)
    neighbors_from_a = meta_store.expand_1hop_neighbors([doc_a_id])
    assert any("NoteB" in c.doc_title for c, _, _ in neighbors_from_a)
    doc_b_id = meta_store.get_all_doc_hashes()["note_b.md"][0]
    backlinks_from_b = meta_store.expand_1hop_neighbors([doc_b_id])
    assert any("NoteA" in c.doc_title for c, _, _ in backlinks_from_b)

    # 5. Delete NoteB -> clean removal
    doc_b.unlink()
    rep4 = idx_mgr.sync_corpus(corpus_tmp, use_llm_vision=False)
    assert rep4.deleted_docs == 1
    idx_mgr.qdrant.close()


def test_temporal_conflict_resolution_prefers_newer_active_note():
    engine = TemporalConflictEngine(alpha=0.16, half_life_days=240.0, reference_date="2026-05-01")
    old_cand = RetrievalCandidate(
        chunk_id="chunk_old11111",
        parent_id="p_old",
        doc_id="doc_old",
        doc_title="向量数据库初版选型记录-2025",
        child_content="Chroma 超时 30s",
        parent_content="2025年采用 Chroma 单机版，超时 30s。",
        created_at="2025-02-12",
        topic_key="vector_db_engine",
        version_status="deprecated",
        rerank_raw_score=0.82,  # Slightly higher raw keyword score!
    )
    new_cand = RetrievalCandidate(
        chunk_id="chunk_new22222",
        parent_id="p_new",
        doc_id="doc_new",
        doc_title="向量检索引擎迁移Qdrant复盘-2026",
        child_content="迁移切换至 Qdrant 超时 4.5s",
        parent_content="已正式废弃 Chroma，2026年3月迁移切换至 Qdrant，超时收紧至 4.5s。",
        created_at="2026-03-18",
        topic_key="vector_db_engine",
        version_status="active",
        rerank_raw_score=0.79,
    )

    ranked = engine.apply_temporal_scores([old_cand, new_cand], enable_temporal=True)
    assert ranked[0].doc_id == "doc_new"  # Active 2026 note promoted to #1!

    alerts = engine.detect_conflicts(ranked)
    assert len(alerts) == 1
    assert alerts[0].topic_key == "vector_db_engine"
    assert alerts[0].newer_doc_title == "向量检索引擎迁移Qdrant复盘-2026"
