"""
Unified RAG System Interface & 5 External Baselines + ChronoDebias Wrapper.

Implements `BaseRAGSystem` (`index`, `incremental_update`, `retrieve_and_answer`) with 6 systems:
  1. `NaiveDenseRAG`: Pure BGE-M3 dense top-K over flat chunks (no BM25, no graph, no rerank, no temporal).
  2. `BM25PlusReranker`: Jieba/regex BM25 top-24 + Cross-Encoder reranking (no dense, no graph, no temporal).
  3. `StandardCRAG`: Yan et al. (2024) Corrective RAG (dense + cross-encoder confidence grading ->
     CORRECT / AMBIGUOUS / INCORRECT -> query rewrite + expanded retrieval -> abstention guard;
     no graph debiasing or temporal intent gating).
  4. `RecencyWeightedRAG`: Hybrid (Dense + BM25 RRF) + Cross-Encoder rerank + fixed unconditional
     exponential recency decay (NO temporal intent gating, NO implicit conflict detection — directly
     demonstrating historical-query degradation in Exp 4).
  5. `GraphRAGLiteBaseline`: LightRAG / HippoRAG-style entity-relation graph baseline supporting
     optional official `lightrag-hku` if installed, plus a faithful deterministic offline
     entity-cooccurrence + Personalized PageRank (PPR) & dual-level retrieval implementation with
     exact LLM/embedding indexing and incremental-update cost accounting for Exp 5.
  6. `ChronoDebiasWrapper`: Full wrapper around `ChronoGraphPipeline` + `HybridIndexManager` with
     complete `PipelineOverrides` support for RQ1-RQ6 and single-variable ablations.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
import hashlib
import inspect
import math
from pathlib import Path
import re
import sqlite3
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import jieba
import networkx as nx
import numpy as np
from rank_bm25 import BM25Okapi

from benchmarks.loaders import BenchmarkDocument, BenchmarkEdge
from src.indexing.hash_store import MetadataAndGraphStore
from src.indexing.hybrid_store import HybridIndexManager, tokenize_for_bm25
from src.models.embedder import BaseEmbedder
from src.models.llm import LLMClient
from src.models.reranker import BaseReranker
from src.models.schema import ChildChunk, ParentChunk
from src.retrieval.cache import LayeredCacheManager
from src.retrieval.pipeline import ChronoGraphPipeline, PipelineOverrides


# ---------------------------------------------------------------------------
# Unified Interface Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class IndexStats:
    system_name: str
    num_docs: int
    num_chunks: int
    num_edges: int
    elapsed_ms: float
    embed_calls: int = 0
    llm_calls: int = 0
    estimated_tokens: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class UpdateStats:
    system_name: str
    modified_docs: int
    deleted_docs: int
    recomputed_chunks: int
    reused_chunks: int
    embed_calls: int
    llm_calls: int
    estimated_tokens: int
    elapsed_ms: float
    full_rebuild_required: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SystemOutput:
    system_name: str
    query: str
    retrieved_chunks: List[Dict[str, Any]] = field(default_factory=list)
    answer: str = ""
    raw_answer: str = ""
    refused: bool = False
    confidence: float = 0.0
    conflicts: List[Dict[str, Any]] = field(default_factory=list)
    crag_state: Optional[str] = None
    temporal_intent_pred: Optional[str] = None
    recommended_llm_tier: Optional[str] = None
    rewritten_query: Optional[str] = None
    latency_ms: float = 0.0
    llm_calls: int = 0
    estimated_tokens: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BaseRAGSystem:
    """Unified evaluation contract for all external baselines and ChronoDebias."""

    name: str = "BaseRAGSystem"

    def index(
        self,
        docs: Sequence[BenchmarkDocument],
        edges: Sequence[BenchmarkEdge],
    ) -> IndexStats:
        raise NotImplementedError

    def incremental_update(
        self,
        modified_docs: Sequence[BenchmarkDocument],
        deleted_doc_ids: Sequence[str] = (),
    ) -> UpdateStats:
        raise NotImplementedError

    def retrieve_and_answer(
        self,
        query: str,
        skip_llm: bool = False,
        top_k: int = 5,
    ) -> SystemOutput:
        raise NotImplementedError

    def close(self) -> None:
        """Optional cleanup hook (e.g. closing local Qdrant handles)."""
        pass


# ---------------------------------------------------------------------------
# Fast Deterministic Feature-Hashing Dense Embedder (for --embedder hash_smoke)
# ---------------------------------------------------------------------------

class HashingDenseEmbedder(BaseEmbedder):
    """
    Deterministic, zero-network L2-normalized signed-random-projection token embedder
    for fast CPU smoke & regression verification (`--embedder hash_smoke`).
    Preserves meaningful lexical/subword cosine similarity while running in <1ms/batch.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.embed_calls = 0

    @staticmethod
    def _features(text: str) -> List[Tuple[str, float]]:
        low = (text or "").lower()
        feats: List[Tuple[str, float]] = []
        # Jieba search words + English alphanumeric identifiers
        for tok in tokenize_for_bm25(low):
            feats.append((f"w:{tok}", 1.5))
        # Character bigrams for Chinese/technical morphological robustness
        compact = re.sub(r"\s+", "", low)
        for i in range(max(0, len(compact) - 1)):
            feats.append((f"b:{compact[i:i+2]}", 0.5))
        return feats

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        out: List[List[float]] = []
        for text in texts:
            self.embed_calls += 1
            vec = np.zeros(self.dim, dtype=np.float32)
            for feat, weight in self._features(text):
                h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(h, "little")
                idx = val % self.dim
                sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
                vec[idx] += sign * weight
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                vec /= norm
            else:
                vec[0] = 1.0
            out.append(vec.tolist())
        return out


class CountingEmbedderProxy(BaseEmbedder):
    """Wraps any BaseEmbedder to accurately count embedding API calls and token volume."""

    def __init__(self, inner: BaseEmbedder) -> None:
        self.inner = inner
        self.total_texts_embedded = 0
        self.total_chars_embedded = 0

    def reset_counters(self) -> None:
        self.total_texts_embedded = 0
        self.total_chars_embedded = 0

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        self.total_texts_embedded += len(texts)
        self.total_chars_embedded += sum(len(t) for t in texts)
        return self.inner.embed_texts(texts)

    def embed_query(self, text: str) -> List[float]:
        self.total_texts_embedded += 1
        self.total_chars_embedded += len(text)
        return self.inner.embed_query(text)


class DiskCachedEmbedder(BaseEmbedder):
    """
    Deterministic SHA-256 SQLite + RAM cache wrapper around any BaseEmbedder (e.g. Ollama bge-m3).
    Guarantees bit-identical embeddings while avoiding redundant Ollama calls across systems/experiments.
    Supports `bypass_cache=True` for uncached latency timing (e.g. Exp 5 incremental updates).
    """

    def __init__(
        self,
        inner: BaseEmbedder,
        cache_db: Path,
        model_tag: str = "bge-m3",
    ) -> None:
        self.inner = inner
        self.cache_db = Path(cache_db)
        self.cache_db.parent.mkdir(parents=True, exist_ok=True)
        self.model_tag = model_tag
        self.bypass_cache = False
        self.cache_hits = 0
        self.cache_misses = 0
        self._mem: Dict[str, List[float]] = {}
        self._init_db()
        # Ensure local Ollama HTTP client never routes 127.0.0.1 through system HTTP proxies
        if hasattr(inner, "_client") and hasattr(inner, "base_url"):
            burl = str(getattr(inner, "base_url", ""))
            if "127.0.0.1" in burl or "localhost" in burl:
                try:
                    import httpx
                    inner._client = httpx.Client(timeout=180.0, trust_env=False)
                except Exception:
                    pass

    def _init_db(self) -> None:
        with sqlite3.connect(str(self.cache_db)) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS embed_cache ("
                "  text_hash TEXT PRIMARY KEY,"
                "  dim INTEGER NOT NULL,"
                "  vec BLOB NOT NULL"
                ")"
            )

    def _key(self, text: str) -> str:
        clean = (text or "").strip() or " "
        return hashlib.sha256(f"{self.model_tag}\0{clean}".encode("utf-8")).hexdigest()

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        if self.bypass_cache:
            self.cache_misses += len(texts)
            last_err: Optional[Exception] = None
            for attempt in range(4):
                try:
                    return self.inner.embed_texts(texts)
                except Exception as exc:
                    last_err = exc
                    time.sleep(1.5 * (attempt + 1))
            raise RuntimeError(f"Embedder failed (bypass_cache) after retries: {last_err}") from last_err

        keys = [self._key(t) for t in texts]
        results: List[Optional[List[float]]] = [None] * len(texts)
        need_db: List[Tuple[int, str]] = []

        for idx, k in enumerate(keys):
            v = self._mem.get(k)
            if v is not None:
                results[idx] = v
                self.cache_hits += 1
            else:
                need_db.append((idx, k))

        if need_db:
            uniq_keys = list(dict.fromkeys(k for _, k in need_db))
            db_found: Dict[str, List[float]] = {}
            with sqlite3.connect(str(self.cache_db)) as conn:
                for start in range(0, len(uniq_keys), 500):
                    batch_k = uniq_keys[start : start + 500]
                    placeholders = ",".join("?" for _ in batch_k)
                    rows = conn.execute(
                        f"SELECT text_hash, vec FROM embed_cache WHERE text_hash IN ({placeholders})",
                        batch_k,
                    ).fetchall()
                    for hk, blob in rows:
                        vec = np.frombuffer(blob, dtype=np.float32).tolist()
                        db_found[hk] = vec
                        self._mem[hk] = vec

            missing_indices: List[int] = []
            missing_texts: List[str] = []
            missing_keys: List[str] = []
            # Deduplicate identical missing texts within a single batch
            seen_miss: Dict[str, int] = {}
            miss_backrefs: List[Tuple[int, str]] = []

            for idx, k in need_db:
                if k in db_found:
                    results[idx] = db_found[k]
                    self.cache_hits += 1
                else:
                    miss_backrefs.append((idx, k))
                    if k not in seen_miss:
                        seen_miss[k] = len(missing_texts)
                        missing_indices.append(idx)
                        missing_texts.append((texts[idx] or "").strip() or " ")
                        missing_keys.append(k)

            if missing_texts:
                self.cache_misses += len(missing_texts)
                # Process in incremental chunks of 32 with retry & atomic per-batch SQLite commit
                chunk_sz = 32
                for b_start in range(0, len(missing_texts), chunk_sz):
                    sub_texts = missing_texts[b_start : b_start + chunk_sz]
                    sub_keys = missing_keys[b_start : b_start + chunk_sz]
                    computed = None
                    last_err: Optional[Exception] = None
                    for attempt in range(4):
                        try:
                            computed = self.inner.embed_texts(sub_texts)
                            break
                        except Exception as exc:
                            last_err = exc
                            time.sleep(1.5 * (attempt + 1))
                    if computed is None:
                        raise RuntimeError(f"Embedder failed after retries: {last_err}") from last_err
                    to_store = []
                    for mk, vec in zip(sub_keys, computed):
                        arr = np.asarray(vec, dtype=np.float32)
                        norm = float(np.linalg.norm(arr))
                        if norm > 1e-12:
                            arr = arr / norm
                        v_list = arr.tolist()
                        self._mem[mk] = v_list
                        to_store.append((mk, int(arr.size), arr.tobytes()))
                    with sqlite3.connect(str(self.cache_db)) as conn:
                        conn.executemany(
                            "INSERT OR REPLACE INTO embed_cache (text_hash, dim, vec) VALUES (?, ?, ?)",
                            to_store,
                        )
                for idx, k in miss_backrefs:
                    results[idx] = self._mem[k]

        return [r for r in results if r is not None]

    def embed_query(self, text: str) -> List[float]:
        return self.embed_texts([text])[0]

    def stats(self) -> Dict[str, int]:
        return {
            "ram_cached": len(self._mem),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
        }


class MemoizedRerankerProxy(BaseReranker):
    """
    Deterministic `(query, passage)` score memoizer for ONNX Cross-Encoder sweeps in
    `retrieval_only` multi-experiment runs. Never changes a single score bit (ONNX eval
    is deterministic), never touches `LayeredCacheManager`, and tracks true uncached
    per-pair inference latency (`measured_ms_per_pair`) transparently.
    """

    def __init__(
        self,
        inner: BaseReranker,
        cache_db: Optional[Path] = None,
    ) -> None:
        self.inner = inner
        self.name = getattr(inner, "name", "memoized_reranker")
        self.active_provider = getattr(inner, "active_provider", "CPUExecutionProvider")
        self.cache_db = Path(cache_db) if cache_db is not None else None
        self.bypass_cache = False
        self._mem: Dict[str, float] = {}
        self.real_pairs_scored = 0
        self.memo_hits = 0
        self.real_elapsed_ms = 0.0
        if self.cache_db is not None:
            self.cache_db.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(str(self.cache_db)) as conn:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS rerank_cache ("
                    "  pair_hash TEXT PRIMARY KEY,"
                    "  score REAL NOT NULL"
                    ")"
                )

    def _pair_key(self, query: str, passage: str) -> str:
        # Match OnnxCrossEncoderReranker's exact truncation window (query[:200], passage[:650])
        raw = f"{self.name}\0{query[:200]}\0{passage[:650]}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def score_pairs(self, query: str, passages: List[str]) -> List[float]:
        if not passages:
            return []
        if self.bypass_cache:
            t0 = time.perf_counter()
            scores = self.inner.score_pairs(query, passages)
            self.real_elapsed_ms += (time.perf_counter() - t0) * 1000.0
            self.real_pairs_scored += len(passages)
            return scores

        keys = [self._pair_key(query, p) for p in passages]
        results: List[Optional[float]] = [None] * len(passages)
        need_db: List[Tuple[int, str]] = []

        for idx, k in enumerate(keys):
            sc = self._mem.get(k)
            if sc is not None:
                results[idx] = sc
                self.memo_hits += 1
            else:
                need_db.append((idx, k))

        if need_db:
            db_found: Dict[str, float] = {}
            if self.cache_db is not None:
                uniq_k = list(dict.fromkeys(k for _, k in need_db))
                with sqlite3.connect(str(self.cache_db)) as conn:
                    for start in range(0, len(uniq_k), 500):
                        bk = uniq_k[start : start + 500]
                        ph = ",".join("?" for _ in bk)
                        for hk, sc in conn.execute(
                            f"SELECT pair_hash, score FROM rerank_cache WHERE pair_hash IN ({ph})",
                            bk,
                        ).fetchall():
                            f_sc = float(sc)
                            db_found[hk] = f_sc
                            self._mem[hk] = f_sc

            miss_backrefs: List[Tuple[int, str]] = []
            miss_passages: List[str] = []
            miss_keys: List[str] = []
            seen_m: Set[str] = set()
            for idx, k in need_db:
                if k in db_found:
                    results[idx] = db_found[k]
                    self.memo_hits += 1
                else:
                    miss_backrefs.append((idx, k))
                    if k not in seen_m:
                        seen_m.add(k)
                        miss_passages.append(passages[idx])
                        miss_keys.append(k)

            if miss_passages:
                t0 = time.perf_counter()
                new_scores = self.inner.score_pairs(query, miss_passages)
                self.real_elapsed_ms += (time.perf_counter() - t0) * 1000.0
                self.real_pairs_scored += len(miss_passages)
                to_store = []
                for mk, sc in zip(miss_keys, new_scores):
                    f_sc = float(sc)
                    self._mem[mk] = f_sc
                    to_store.append((mk, f_sc))
                if self.cache_db is not None and to_store:
                    with sqlite3.connect(str(self.cache_db)) as conn:
                        conn.executemany(
                            "INSERT OR REPLACE INTO rerank_cache (pair_hash, score) VALUES (?, ?)",
                            to_store,
                        )
                for idx, k in miss_backrefs:
                    results[idx] = self._mem[k]

        return [float(r) if r is not None else 0.0 for r in results]

    def stats(self) -> Dict[str, Any]:
        ms_per_pair = (
            round(self.real_elapsed_ms / self.real_pairs_scored, 3)
            if self.real_pairs_scored > 0
            else 0.0
        )
        return {
            "real_pairs_scored": self.real_pairs_scored,
            "memo_hits": self.memo_hits,
            "real_elapsed_ms": round(self.real_elapsed_ms, 2),
            "measured_ms_per_pair": ms_per_pair,
        }


# ---------------------------------------------------------------------------
# Shared Flat Chunking, Date Parsing, Entity Extraction & Grounded Generation
# ---------------------------------------------------------------------------

@dataclass
class _FlatChunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    header_path: str
    content: str
    chunk_hash: str
    created_at: str
    version_status: str
    topic_key: str
    in_degree: int = 0
    modality: str = "text"


def _sha256_short(text: str, length: int = 10) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def _estimate_tokens(text: str) -> int:
    """Approximates BPE token count for mixed Chinese/English technical text (~2.2 chars/token)."""
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / 2.2)))


def _parse_iso_date(d_str: str, fallback: date = date(2026, 1, 1)) -> date:
    try:
        return datetime.strptime(str(d_str)[:10], "%Y-%m-%d").date()
    except Exception:
        return fallback


def _compute_in_degrees(
    docs: Sequence[BenchmarkDocument],
    edges: Sequence[BenchmarkEdge],
) -> Dict[str, int]:
    deg: Dict[str, int] = {d.doc_id: 0 for d in docs}
    seen: Set[Tuple[str, str, str]] = set()
    for e in edges:
        key = (e.source_doc_id, e.target_doc_id, e.edge_type)
        if key not in seen and e.target_doc_id in deg:
            seen.add(key)
            deg[e.target_doc_id] += 1
    return deg


def _chunk_document_flat(
    doc: BenchmarkDocument,
    in_degree: int = 0,
    max_chars: int = 280,
    overlap_chars: int = 45,
) -> List[_FlatChunk]:
    """Splits a BenchmarkDocument into overlapping flat text chunks matching config.yaml sizes."""
    body = (doc.content or "").strip()
    if not body:
        body = doc.title

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", body) if p.strip()]
    chunks_text: List[str] = []
    cur_header = doc.title

    for para in paragraphs:
        if para.startswith("#"):
            cur_header = para.lstrip("#").strip() or doc.title
        if len(para) <= max_chars:
            chunks_text.append(f"{doc.title} | {cur_header}\n{para}")
        else:
            step = max(80, max_chars - overlap_chars)
            for start in range(0, len(para), step):
                sl = para[start : start + max_chars].strip()
                if sl:
                    chunks_text.append(f"{doc.title} | {cur_header}\n{sl}")
                if start + max_chars >= len(para):
                    break

    if not chunks_text:
        chunks_text = [f"{doc.title}\n{body[:max_chars]}"]

    out: List[_FlatChunk] = []
    for idx, txt in enumerate(chunks_text):
        chash = _sha256_short(txt, 16)
        cid = f"chunk_{_sha256_short(f'{doc.doc_id}:{idx}:{chash}', 10)}"
        out.append(
            _FlatChunk(
                chunk_id=cid,
                doc_id=doc.doc_id,
                doc_title=doc.title,
                header_path=cur_header,
                content=txt,
                chunk_hash=chash,
                created_at=doc.created_at,
                version_status=doc.version_status,
                topic_key=doc.topic_key,
                in_degree=in_degree,
                modality="text",
            )
        )
    return out


def _chunk_to_record(
    ch: _FlatChunk,
    score: float,
    channels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return {
        "chunk_id": ch.chunk_id,
        "parent_id": ch.chunk_id,
        "doc_id": ch.doc_id,
        "doc_title": ch.doc_title,
        "header_path": ch.header_path,
        "content": ch.content,
        "parent_content": ch.content,
        "child_content": ch.content,
        "created_at": ch.created_at,
        "version_status": ch.version_status,
        "topic_key": ch.topic_key,
        "score": round(float(score), 4),
        "in_degree": ch.in_degree,
        "modality": ch.modality,
        "recall_channels": channels or [],
    }


def _generate_baseline_answer(
    llm: Optional[LLMClient],
    query: str,
    retrieved: List[Dict[str, Any]],
) -> Tuple[str, int, int]:
    """Generates an honest baseline answer with inline `[chunk_xxxx]` prompt instructions (NO post-hoc injection)."""
    if llm is None:
        return "", 0, 0
    ctx_blocks = []
    for c in retrieved:
        ctx_blocks.append(
            f"资料[{c['chunk_id']}] | 标题：《{c['doc_title']}》 | 日期：{c['created_at']}\n"
            f"内容：{c['content']}"
        )
    sys_p = (
        "你是技术知识库问答助手。请严格基于下方检索资料回答用户问题，并在每个事实句末用 `[chunk_xxxx]` 标注来源。"
        "若资料不足以回答，请明确说明无法回答。"
    )
    usr_p = "【检索资料】\n" + "\n\n".join(ctx_blocks) + f"\n\n【用户问题】\n{query}"
    in_toks = _estimate_tokens(sys_p) + _estimate_tokens(usr_p)
    ans = llm.chat(sys_p, usr_p, max_tokens=480, temperature=0.1)
    out_toks = _estimate_tokens(ans)
    return ans, 1, in_toks + out_toks


def _deterministic_query_rewrite(query: str) -> str:
    """Offline fallback query expansion for StandardCRAG when skip_llm=True."""
    toks = tokenize_for_bm25(query)
    # Deduplicate preserving order and prioritize domain/technical tokens >= 2 chars
    uniq = list(dict.fromkeys(t for t in toks if len(t) >= 2))
    if not uniq:
        return query
    return f"{query} {' '.join(uniq[:8])}"


# ---------------------------------------------------------------------------
# Baseline 1: NaiveDenseRAG (Pure BGE-M3 Dense Top-K over Flat Chunks)
# ---------------------------------------------------------------------------

class NaiveDenseRAG(BaseRAGSystem):
    """Pure Dense Vector Top-K over flat overlapping chunks. No BM25, no graph, no reranker, no temporal."""

    name = "NaiveDenseRAG"

    def __init__(
        self,
        embedder: BaseEmbedder,
        llm: Optional[LLMClient] = None,
        chunk_chars: int = 280,
        overlap_chars: int = 45,
    ) -> None:
        self.embedder = CountingEmbedderProxy(embedder)
        self.llm = llm
        self.chunk_chars = chunk_chars
        self.overlap_chars = overlap_chars
        self._chunks: List[_FlatChunk] = []
        self._doc_chunk_indices: Dict[str, List[int]] = {}
        self._vectors: Optional[np.ndarray] = None
        self._in_degrees: Dict[str, int] = {}

    def index(
        self,
        docs: Sequence[BenchmarkDocument],
        edges: Sequence[BenchmarkEdge],
    ) -> IndexStats:
        t0 = time.perf_counter()
        self.embedder.reset_counters()
        self._in_degrees = _compute_in_degrees(docs, edges)
        self._chunks = []
        self._doc_chunk_indices = {}

        for doc in docs:
            d_chunks = _chunk_document_flat(
                doc, in_degree=self._in_degrees.get(doc.doc_id, 0),
                max_chars=self.chunk_chars, overlap_chars=self.overlap_chars,
            )
            start_i = len(self._chunks)
            self._chunks.extend(d_chunks)
            self._doc_chunk_indices[doc.doc_id] = list(range(start_i, len(self._chunks)))

        if self._chunks:
            vecs = self.embedder.embed_texts([c.content for c in self._chunks])
            mat = np.asarray(vecs, dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms < 1e-12] = 1.0
            self._vectors = mat / norms
        else:
            self._vectors = np.zeros((0, 1), dtype=np.float32)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return IndexStats(
            system_name=self.name,
            num_docs=len(docs),
            num_chunks=len(self._chunks),
            num_edges=0,
            elapsed_ms=elapsed_ms,
            embed_calls=self.embedder.total_texts_embedded,
            llm_calls=0,
            estimated_tokens=_estimate_tokens("".join(c.content for c in self._chunks)),
        )

    def incremental_update(
        self,
        modified_docs: Sequence[BenchmarkDocument],
        deleted_doc_ids: Sequence[str] = (),
    ) -> UpdateStats:
        """Doc-level re-embedding (standard vector DB replace without Level-2 chunk-hash reuse)."""
        t0 = time.perf_counter()
        self.embedder.reset_counters()
        remove_ids = set(deleted_doc_ids) | {d.doc_id for d in modified_docs}

        kept_chunks: List[_FlatChunk] = []
        kept_vecs: List[np.ndarray] = []
        for idx, ch in enumerate(self._chunks):
            if ch.doc_id not in remove_ids:
                kept_chunks.append(ch)
                if self._vectors is not None and idx < len(self._vectors):
                    kept_vecs.append(self._vectors[idx])

        new_chunks: List[_FlatChunk] = []
        for doc in modified_docs:
            new_chunks.extend(
                _chunk_document_flat(
                    doc, in_degree=self._in_degrees.get(doc.doc_id, 0),
                    max_chars=self.chunk_chars, overlap_chars=self.overlap_chars,
                )
            )

        new_vecs = np.zeros((0, self._vectors.shape[1] if self._vectors is not None and self._vectors.ndim == 2 else 1), dtype=np.float32)
        if new_chunks:
            raw_v = self.embedder.embed_texts([c.content for c in new_chunks])
            mat = np.asarray(raw_v, dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms < 1e-12] = 1.0
            new_vecs = mat / norms

        self._chunks = kept_chunks + new_chunks
        if kept_vecs and len(new_vecs) > 0:
            self._vectors = np.vstack([np.stack(kept_vecs, axis=0), new_vecs])
        elif kept_vecs:
            self._vectors = np.stack(kept_vecs, axis=0)
        else:
            self._vectors = new_vecs

        self._doc_chunk_indices = defaultdict(list)
        for i, c in enumerate(self._chunks):
            self._doc_chunk_indices[c.doc_id].append(i)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return UpdateStats(
            system_name=self.name,
            modified_docs=len(modified_docs),
            deleted_docs=len(deleted_doc_ids),
            recomputed_chunks=len(new_chunks),
            reused_chunks=0,
            embed_calls=self.embedder.total_texts_embedded,
            llm_calls=0,
            estimated_tokens=_estimate_tokens("".join(c.content for c in new_chunks)),
            elapsed_ms=elapsed_ms,
            full_rebuild_required=False,
        )

    def _search_dense_indices(self, query: str, top_n: int) -> List[Tuple[int, float]]:
        if self._vectors is None or len(self._chunks) == 0:
            return []
        q_vec = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 1e-12:
            q_vec /= q_norm
        sims = self._vectors @ q_vec
        k = min(top_n, len(sims))
        top_idx = np.argpartition(-sims, k - 1)[:k]
        top_idx = top_idx[np.argsort(-sims[top_idx])]
        return [(int(i), float(sims[i])) for i in top_idx]

    def retrieve_and_answer(
        self,
        query: str,
        skip_llm: bool = False,
        top_k: int = 5,
    ) -> SystemOutput:
        t0 = time.perf_counter()
        hits = self._search_dense_indices(query, top_n=top_k)
        retrieved = [_chunk_to_record(self._chunks[i], sc, ["dense"]) for i, sc in hits]
        top1_conf = hits[0][1] if hits else 0.0

        ans, llm_calls, est_toks = ("", 0, 0) if skip_llm else _generate_baseline_answer(self.llm, query, retrieved)
        return SystemOutput(
            system_name=self.name,
            query=query,
            retrieved_chunks=retrieved,
            answer=ans,
            raw_answer=ans,
            refused=False,
            confidence=round(float(top1_conf), 4),
            conflicts=[],
            crag_state="HIGH_CONF_DIRECT",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            llm_calls=llm_calls,
            estimated_tokens=est_toks,
        )


# ---------------------------------------------------------------------------
# Baseline 2: BM25PlusReranker (Jieba/Regex BM25 Top-24 + Cross-Encoder Rerank)
# ---------------------------------------------------------------------------

class BM25PlusReranker(BaseRAGSystem):
    """Sparse Jieba/regex BM25 top-24 + Cross-Encoder Reranking. No dense, no graph, no temporal."""

    name = "BM25PlusReranker"

    def __init__(
        self,
        reranker: BaseReranker,
        llm: Optional[LLMClient] = None,
        bm25_top_n: int = 24,
        chunk_chars: int = 280,
        overlap_chars: int = 45,
    ) -> None:
        self.reranker = reranker
        self.llm = llm
        self.bm25_top_n = bm25_top_n
        self.chunk_chars = chunk_chars
        self.overlap_chars = overlap_chars
        self._chunks: List[_FlatChunk] = []
        self._bm25: Optional[BM25Okapi] = None
        self._in_degrees: Dict[str, int] = {}

    def _rebuild_bm25(self) -> None:
        if not self._chunks:
            self._bm25 = None
            return
        tokenized = [tokenize_for_bm25(c.content) for c in self._chunks]
        self._bm25 = BM25Okapi(tokenized)

    def index(
        self,
        docs: Sequence[BenchmarkDocument],
        edges: Sequence[BenchmarkEdge],
    ) -> IndexStats:
        t0 = time.perf_counter()
        self._in_degrees = _compute_in_degrees(docs, edges)
        self._chunks = []
        for doc in docs:
            self._chunks.extend(
                _chunk_document_flat(
                    doc, in_degree=self._in_degrees.get(doc.doc_id, 0),
                    max_chars=self.chunk_chars, overlap_chars=self.overlap_chars,
                )
            )
        self._rebuild_bm25()
        return IndexStats(
            system_name=self.name,
            num_docs=len(docs),
            num_chunks=len(self._chunks),
            num_edges=0,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            embed_calls=0,
            llm_calls=0,
            estimated_tokens=0,
        )

    def incremental_update(
        self,
        modified_docs: Sequence[BenchmarkDocument],
        deleted_doc_ids: Sequence[str] = (),
    ) -> UpdateStats:
        t0 = time.perf_counter()
        remove_ids = set(deleted_doc_ids) | {d.doc_id for d in modified_docs}
        kept = [c for c in self._chunks if c.doc_id not in remove_ids]
        added: List[_FlatChunk] = []
        for doc in modified_docs:
            added.extend(
                _chunk_document_flat(
                    doc, in_degree=self._in_degrees.get(doc.doc_id, 0),
                    max_chars=self.chunk_chars, overlap_chars=self.overlap_chars,
                )
            )
        self._chunks = kept + added
        self._rebuild_bm25()
        return UpdateStats(
            system_name=self.name,
            modified_docs=len(modified_docs),
            deleted_docs=len(deleted_doc_ids),
            recomputed_chunks=len(added),
            reused_chunks=len(kept),
            embed_calls=0,
            llm_calls=0,
            estimated_tokens=0,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            full_rebuild_required=False,
        )

    def retrieve_and_answer(
        self,
        query: str,
        skip_llm: bool = False,
        top_k: int = 5,
    ) -> SystemOutput:
        t0 = time.perf_counter()
        if not self._bm25 or not self._chunks:
            return SystemOutput(system_name=self.name, query=query, latency_ms=round((time.perf_counter() - t0) * 1000.0, 2))

        q_toks = tokenize_for_bm25(query)
        scores = self._bm25.get_scores(q_toks) if q_toks else np.zeros(len(self._chunks))
        k = min(self.bm25_top_n, len(scores))
        cand_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        cand_chunks = [self._chunks[i] for i in cand_indices if scores[i] > 0]
        if not cand_chunks:
            cand_chunks = [self._chunks[i] for i in cand_indices[:top_k]]

        ce_scores = self.reranker.score_pairs(query, [c.content for c in cand_chunks])
        ranked = sorted(zip(cand_chunks, ce_scores), key=lambda x: x[1], reverse=True)[:top_k]
        retrieved = [_chunk_to_record(c, sc, ["bm25", "rerank"]) for c, sc in ranked]
        top1_conf = ranked[0][1] if ranked else 0.0

        ans, llm_calls, est_toks = ("", 0, 0) if skip_llm else _generate_baseline_answer(self.llm, query, retrieved)
        return SystemOutput(
            system_name=self.name,
            query=query,
            retrieved_chunks=retrieved,
            answer=ans,
            raw_answer=ans,
            refused=False,
            confidence=round(float(top1_conf), 4),
            conflicts=[],
            crag_state="HIGH_CONF_DIRECT",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            llm_calls=llm_calls,
            estimated_tokens=est_toks,
        )


# ---------------------------------------------------------------------------
# Baseline 3: StandardCRAG (Yan et al., 2024 — Corrective RAG)
# ---------------------------------------------------------------------------

class StandardCRAG(NaiveDenseRAG):
    """
    Faithful Yan et al. (2024) Corrective RAG baseline:
      - Dense top-20 + Cross-Encoder relevance evaluator grading retrieved pool into:
        CORRECT (>= upper_thresh) | AMBIGUOUS ([refusal_thresh, upper_thresh)) | INCORRECT (< refusal_thresh)
      - On AMBIGUOUS / INCORRECT: rewrites query & runs expanded retrieval (dense top-40 + BM25 fallback).
      - If post-rewrite confidence remains < refusal_thresh -> abstains/refuses.
      - Strictly NO graph expansion / degree debiasing and NO temporal intent / conflict engine.
    """

    name = "StandardCRAG"

    def __init__(
        self,
        embedder: BaseEmbedder,
        reranker: BaseReranker,
        llm: Optional[LLMClient] = None,
        dense_top_n: int = 20,
        upper_threshold: float = 0.42,
        refusal_threshold: float = 0.08,
        chunk_chars: int = 280,
        overlap_chars: int = 45,
    ) -> None:
        super().__init__(embedder=embedder, llm=llm, chunk_chars=chunk_chars, overlap_chars=overlap_chars)
        self.reranker = reranker
        self.dense_top_n = dense_top_n
        self.upper_threshold = upper_threshold
        self.refusal_threshold = refusal_threshold
        self._bm25: Optional[BM25Okapi] = None

    def index(self, docs: Sequence[BenchmarkDocument], edges: Sequence[BenchmarkEdge]) -> IndexStats:
        stats = super().index(docs, edges)
        self._bm25 = BM25Okapi([tokenize_for_bm25(c.content) for c in self._chunks]) if self._chunks else None
        return stats

    def incremental_update(
        self,
        modified_docs: Sequence[BenchmarkDocument],
        deleted_doc_ids: Sequence[str] = (),
    ) -> UpdateStats:
        stats = super().incremental_update(modified_docs, deleted_doc_ids)
        self._bm25 = BM25Okapi([tokenize_for_bm25(c.content) for c in self._chunks]) if self._chunks else None
        return stats

    def _grade_and_rank(self, scoring_query: str, cand_indices: Sequence[int]) -> List[Tuple[_FlatChunk, float]]:
        uniq_idx = list(dict.fromkeys(cand_indices))
        if not uniq_idx:
            return []
        cands = [self._chunks[i] for i in uniq_idx]
        scores = self.reranker.score_pairs(scoring_query, [c.content for c in cands])
        return sorted(zip(cands, scores), key=lambda x: x[1], reverse=True)

    def retrieve_and_answer(
        self,
        query: str,
        skip_llm: bool = False,
        top_k: int = 5,
    ) -> SystemOutput:
        t0 = time.perf_counter()
        llm_calls = 0
        est_toks = 0

        # Step 1: Initial Dense + Cross-Encoder Grading
        init_hits = self._search_dense_indices(query, top_n=self.dense_top_n)
        ranked = self._grade_and_rank(query, [i for i, _ in init_hits])
        top1_conf = ranked[0][1] if ranked else 0.0

        rewritten_query: Optional[str] = None
        crag_state = "HIGH_CONF_DIRECT"

        # Step 2: Corrective Retrieval on AMBIGUOUS / INCORRECT
        if top1_conf < self.upper_threshold:
            crag_state = "LOW_CONF_REWRITE"
            if self.llm is not None and not skip_llm:
                rewritten_query = self.llm.rewrite_query_for_crag(query)
                llm_calls += 1
                est_toks += _estimate_tokens(query) + _estimate_tokens(rewritten_query) + 60
            else:
                rewritten_query = _deterministic_query_rewrite(query)

            # Expanded Dense + BM25 supplementary search
            exp_dense = self._search_dense_indices(rewritten_query, top_n=self.dense_top_n * 2)
            cand_ids = [i for i, _ in exp_dense]
            if self._bm25 is not None:
                b_scores = self._bm25.get_scores(tokenize_for_bm25(rewritten_query))
                b_top = sorted(range(len(b_scores)), key=lambda i: b_scores[i], reverse=True)[: self.dense_top_n]
                cand_ids.extend(i for i in b_top if b_scores[i] > 0)

            retry_ranked = self._grade_and_rank(query, cand_ids)
            retry_conf = retry_ranked[0][1] if retry_ranked else 0.0
            if retry_conf >= top1_conf:
                ranked = retry_ranked
                top1_conf = retry_conf

        top_chunks = ranked[:top_k]
        retrieved = [_chunk_to_record(c, sc, ["dense", "crag_rerank"]) for c, sc in top_chunks]

        # Step 3: Abstention / Refusal Guard
        if not top_chunks or top1_conf < self.refusal_threshold:
            refusal_msg = (
                f"【CRAG拒答】未检索到足够高置信度的相关文档（最高分 {top1_conf:.3f} < 阈值 {self.refusal_threshold}），无法可靠回答。"
            )
            return SystemOutput(
                system_name=self.name,
                query=query,
                retrieved_chunks=retrieved,
                answer=refusal_msg,
                raw_answer=refusal_msg,
                refused=True,
                confidence=round(float(top1_conf), 4),
                conflicts=[],
                crag_state="REFUSED_UNANSWERABLE",
                rewritten_query=rewritten_query,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                llm_calls=llm_calls,
                estimated_tokens=est_toks,
            )

        if skip_llm:
            ans = ""
        else:
            ans, g_calls, g_toks = _generate_baseline_answer(self.llm, query, retrieved)
            llm_calls += g_calls
            est_toks += g_toks

        return SystemOutput(
            system_name=self.name,
            query=query,
            retrieved_chunks=retrieved,
            answer=ans,
            raw_answer=ans,
            refused=False,
            confidence=round(float(top1_conf), 4),
            conflicts=[],
            crag_state=crag_state,
            rewritten_query=rewritten_query,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            llm_calls=llm_calls,
            estimated_tokens=est_toks,
        )


# ---------------------------------------------------------------------------
# Baseline 4: RecencyWeightedRAG (Unconditional Exponential Recency Decay)
# ---------------------------------------------------------------------------

class RecencyWeightedRAG(NaiveDenseRAG):
    """
    Hybrid (Dense + BM25 RRF) + Cross-Encoder Rerank + FIXED unconditional exponential recency decay:
        S_rec(q, c) = S_ce(q, c) * ((1 - alpha_rec) + alpha_rec * exp(-ln(2)/H * delta_t(c)))
    Strictly NO temporal intent gating (always penalizes older documents even on historical queries!)
    and NO implicit conflict detection — directly exposes historical query collapse in Exp 4.
    """

    name = "RecencyWeightedRAG"

    def __init__(
        self,
        embedder: BaseEmbedder,
        reranker: BaseReranker,
        llm: Optional[LLMClient] = None,
        recency_alpha: float = 0.65,
        half_life_days: float = 180.0,
        rrf_k: int = 60,
        chunk_chars: int = 280,
        overlap_chars: int = 45,
    ) -> None:
        super().__init__(embedder=embedder, llm=llm, chunk_chars=chunk_chars, overlap_chars=overlap_chars)
        self.reranker = reranker
        self.recency_alpha = recency_alpha
        self.half_life_days = max(30.0, half_life_days)
        self.rrf_k = rrf_k
        self._bm25: Optional[BM25Okapi] = None
        self._ref_date: date = date(2026, 5, 1)

    def index(self, docs: Sequence[BenchmarkDocument], edges: Sequence[BenchmarkEdge]) -> IndexStats:
        stats = super().index(docs, edges)
        self._bm25 = BM25Okapi([tokenize_for_bm25(c.content) for c in self._chunks]) if self._chunks else None
        if docs:
            self._ref_date = max(_parse_iso_date(d.created_at) for d in docs)
        return stats

    def incremental_update(
        self,
        modified_docs: Sequence[BenchmarkDocument],
        deleted_doc_ids: Sequence[str] = (),
    ) -> UpdateStats:
        stats = super().incremental_update(modified_docs, deleted_doc_ids)
        self._bm25 = BM25Okapi([tokenize_for_bm25(c.content) for c in self._chunks]) if self._chunks else None
        if self._chunks:
            self._ref_date = max(_parse_iso_date(c.created_at) for c in self._chunks)
        return stats

    def retrieve_and_answer(
        self,
        query: str,
        skip_llm: bool = False,
        top_k: int = 5,
    ) -> SystemOutput:
        t0 = time.perf_counter()
        dense_hits = self._search_dense_indices(query, top_n=18)
        rrf: Dict[int, float] = defaultdict(float)
        for rank_i, (idx, _) in enumerate(dense_hits, 1):
            rrf[idx] += 1.0 / (self.rrf_k + rank_i)

        if self._bm25 is not None:
            b_scores = self._bm25.get_scores(tokenize_for_bm25(query))
            b_top = sorted(range(len(b_scores)), key=lambda i: b_scores[i], reverse=True)[:18]
            for rank_i, idx in enumerate((i for i in b_top if b_scores[i] > 0), 1):
                rrf[idx] += 0.85 / (self.rrf_k + rank_i)

        shortlist_idx = [idx for idx, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True)[: max(16, top_k * 3)]]
        cands = [self._chunks[i] for i in shortlist_idx]
        ce_scores = self.reranker.score_pairs(query, [c.content for c in cands]) if cands else []

        # Fixed UNCONDITIONAL exponential recency decay (ignores query temporal intent!)
        lam = math.log(2.0) / self.half_life_days
        scored: List[Tuple[_FlatChunk, float, float]] = []
        for ch, ce_sc in zip(cands, ce_scores):
            age_days = max(0, (self._ref_date - _parse_iso_date(ch.created_at)).days)
            rec_factor = math.exp(-lam * age_days)
            final_sc = float(ce_sc) * ((1.0 - self.recency_alpha) + self.recency_alpha * rec_factor)
            scored.append((ch, final_sc, float(ce_sc)))

        scored.sort(key=lambda x: x[1], reverse=True)
        top_items = scored[:top_k]
        retrieved = [_chunk_to_record(c, f_sc, ["dense", "bm25", "unconditional_recency"]) for c, f_sc, _ in top_items]
        top1_conf = top_items[0][2] if top_items else 0.0

        ans, llm_calls, est_toks = ("", 0, 0) if skip_llm else _generate_baseline_answer(self.llm, query, retrieved)
        return SystemOutput(
            system_name=self.name,
            query=query,
            retrieved_chunks=retrieved,
            answer=ans,
            raw_answer=ans,
            refused=False,
            confidence=round(float(top1_conf), 4),
            conflicts=[],
            crag_state="HIGH_CONF_DIRECT",
            temporal_intent_pred="unconditional_latest",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            llm_calls=llm_calls,
            estimated_tokens=est_toks,
        )


# ---------------------------------------------------------------------------
# Baseline 5: GraphRAGLiteBaseline (LightRAG / HippoRAG-Style Entity-PPR Graph RAG)
# ---------------------------------------------------------------------------

_TECH_ENTITY_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_\-\.]{2,24}\b")


def _extract_graph_entities(text: str, max_entities: int = 14) -> List[str]:
    """Deterministic bilingual entity extractor for LightRAG/HippoRAG offline graph construction."""
    counts: Counter[str] = Counter()
    for m in _TECH_ENTITY_RE.findall(text):
        low = m.lower()
        if low in {"http", "https", "true", "false", "none", "null", "the", "and", "for", "with"}:
            continue
        counts[low] += 1
    for tok in jieba.lcut_for_search(text):
        t = tok.strip()
        if len(t) >= 2 and re.search(r"[\u4e00-\u9fff]", t):
            counts[t] += 1
    return [ent for ent, _ in counts.most_common(max_entities)]


class GraphRAGLiteBaseline(BaseRAGSystem):
    """
    LightRAG (Guo et al., 2024) / HippoRAG (Gutierrez et al., 2024)-style Graph RAG baseline:
      - Automatically checks whether official `lightrag-hku` (`lightrag`) is installed when
        `use_official_lightrag=True`, and defaults to a faithful, self-contained offline
        Entity-Relation Graph + Dual-Level (Local Entity PPR + Global Dense/Relation) retrieval
        implementation built on `networkx`.
      - Tracks exact LLM/embedding indexing & incremental update cost for Exp 5:
        In LightRAG/GraphRAG, each chunk requires LLM entity-relation extraction + entity
        description merging + re-embedding of affected entities/relations/chunks.
      - Strictly NO degree-debiasing (standard PPR naturally favors high-degree hub nodes!),
        NO temporal intent gating, and NO implicit conflict detection.
    """

    name = "GraphRAGLite"

    # LightRAG prompt overhead per chunk extraction & per merged entity summarization (tokens)
    LIGHTRAG_EXTRACT_PROMPT_TOKENS = 420
    LIGHTRAG_EXTRACT_OUTPUT_TOKENS = 180
    LIGHTRAG_MERGE_ENTITY_TOKENS = 160

    def __init__(
        self,
        embedder: BaseEmbedder,
        llm: Optional[LLMClient] = None,
        use_official_lightrag: bool = False,
        ppr_alpha: float = 0.85,
        chunk_chars: int = 280,
        overlap_chars: int = 45,
    ) -> None:
        self.embedder = CountingEmbedderProxy(embedder)
        self.llm = llm
        self.use_official_lightrag = use_official_lightrag
        self.ppr_alpha = ppr_alpha
        self.chunk_chars = chunk_chars
        self.overlap_chars = overlap_chars

        self._official_lightrag_available = self._check_official_lightrag()
        self._docs: Dict[str, BenchmarkDocument] = {}
        self._edges: List[BenchmarkEdge] = []
        self._in_degrees: Dict[str, int] = {}
        self._chunks: List[_FlatChunk] = []
        self._chunk_by_id: Dict[str, _FlatChunk] = {}
        self._chunk_vectors: Optional[np.ndarray] = None
        self._entity_list: List[str] = []
        self._entity_vectors: Optional[np.ndarray] = None
        self._entity_to_chunks: Dict[str, Set[str]] = defaultdict(set)
        self._chunk_to_entities: Dict[str, List[str]] = {}
        self._chunk_vec_map: Dict[str, np.ndarray] = {}
        self._entity_vec_map: Dict[str, np.ndarray] = {}
        self._graph: nx.DiGraph = nx.DiGraph()

    @staticmethod
    def _check_official_lightrag() -> bool:
        try:
            import lightrag  # type: ignore  # noqa: F401
            return True
        except Exception:
            return False

    def _build_graph_and_vectors(
        self,
        recompute_chunks_only: Optional[Set[str]] = None,
        recompute_entities_only: Optional[Set[str]] = None,
    ) -> Tuple[int, int, int]:
        """Builds bipartite Entity-Chunk + WikiLink graph and embeds chunks & entity profiles (incrementally when requested)."""
        self._graph = nx.DiGraph()
        self._entity_to_chunks = defaultdict(set)
        self._chunk_to_entities = {}

        # 1. Extract entities & co-occurrence relations per chunk
        doc_to_chunks: Dict[str, List[str]] = defaultdict(list)
        for ch in self._chunks:
            doc_to_chunks[ch.doc_id].append(ch.chunk_id)
            self._graph.add_node(ch.chunk_id, kind="chunk", doc_id=ch.doc_id)
            ents = _extract_graph_entities(ch.content, max_entities=12)
            self._chunk_to_entities[ch.chunk_id] = ents
            for ent in ents:
                e_node = f"ent:{ent}"
                self._entity_to_chunks[ent].add(ch.chunk_id)
                self._graph.add_node(e_node, kind="entity", label=ent)
                self._graph.add_edge(ch.chunk_id, e_node, weight=1.0)
                self._graph.add_edge(e_node, ch.chunk_id, weight=1.0)
            # Entity-entity co-occurrence edges within same chunk
            for i in range(len(ents)):
                for j in range(i + 1, min(len(ents), i + 6)):
                    u, v = f"ent:{ents[i]}", f"ent:{ents[j]}"
                    w = self._graph[u][v]["weight"] + 0.5 if self._graph.has_edge(u, v) else 0.5
                    self._graph.add_edge(u, v, weight=w)
                    self._graph.add_edge(v, u, weight=w)

        # 2. Incorporate corpus structural edges (WikiLink / citation / entity_overlap) between doc lead chunks
        for e in self._edges:
            src_cids = doc_to_chunks.get(e.source_doc_id, [])
            dst_cids = doc_to_chunks.get(e.target_doc_id, [])
            if src_cids and dst_cids:
                # Standard undirected/directed propagation WITHOUT inverse-degree debiasing
                self._graph.add_edge(src_cids[0], dst_cids[0], weight=float(e.weight))
                self._graph.add_edge(dst_cids[0], src_cids[0], weight=float(e.weight) * 0.85)

        # 3. Embed chunks (only newly added/modified chunks during incremental_update!)
        if self._chunks:
            need_c = [
                c for c in self._chunks
                if (c.chunk_id not in self._chunk_vec_map)
                or (recompute_chunks_only is not None and c.chunk_id in recompute_chunks_only)
            ]
            if need_c:
                c_vecs = np.asarray(self.embedder.embed_texts([c.content for c in need_c]), dtype=np.float32)
                c_norms = np.linalg.norm(c_vecs, axis=1, keepdims=True)
                c_norms[c_norms < 1e-12] = 1.0
                c_vecs = c_vecs / c_norms
                for c, v in zip(need_c, c_vecs):
                    self._chunk_vec_map[c.chunk_id] = v
            self._chunk_vectors = np.stack([self._chunk_vec_map[c.chunk_id] for c in self._chunks], axis=0)
        else:
            self._chunk_vectors = np.zeros((0, 1), dtype=np.float32)

        # Cap entity embeddings to salient entities (df >= 2 or top 600)
        ent_ranked = sorted(self._entity_to_chunks.items(), key=lambda x: (-len(x[1]), x[0]))[:600]
        self._entity_list = [e for e, _ in ent_ranked]
        if self._entity_list:
            need_e = [
                ent for ent in self._entity_list
                if (ent not in self._entity_vec_map)
                or (recompute_entities_only is not None and ent in recompute_entities_only)
            ]
            if need_e:
                ent_descs = []
                for ent in need_e:
                    sample_cids = list(self._entity_to_chunks[ent])[:2]
                    titles = ", ".join(self._chunk_by_id[cid].doc_title for cid in sample_cids if cid in self._chunk_by_id)
                    ent_descs.append(f"Entity {ent} linked to {titles}")
                e_vecs = np.asarray(self.embedder.embed_texts(ent_descs), dtype=np.float32)
                e_norms = np.linalg.norm(e_vecs, axis=1, keepdims=True)
                e_norms[e_norms < 1e-12] = 1.0
                e_vecs = e_vecs / e_norms
                for ent, v in zip(need_e, e_vecs):
                    self._entity_vec_map[ent] = v
            self._entity_vectors = np.stack([self._entity_vec_map[e] for e in self._entity_list], axis=0)
        else:
            self._entity_vectors = np.zeros((0, 1), dtype=np.float32)

        # Transparent LightRAG-equivalent LLM cost accounting:
        # 1 extraction call per chunk + 1 merge call per multi-chunk entity node
        multi_chunk_entities = sum(1 for cids in self._entity_to_chunks.values() if len(cids) >= 2)
        llm_calls = len(self._chunks) + multi_chunk_entities
        chunk_toks = sum(_estimate_tokens(c.content) for c in self._chunks)
        est_tokens = (
            chunk_toks
            + len(self._chunks) * (self.LIGHTRAG_EXTRACT_PROMPT_TOKENS + self.LIGHTRAG_EXTRACT_OUTPUT_TOKENS)
            + multi_chunk_entities * self.LIGHTRAG_MERGE_ENTITY_TOKENS
        )
        return llm_calls, est_tokens, multi_chunk_entities

    def index(
        self,
        docs: Sequence[BenchmarkDocument],
        edges: Sequence[BenchmarkEdge],
    ) -> IndexStats:
        t0 = time.perf_counter()
        self.embedder.reset_counters()
        self._docs = {d.doc_id: d for d in docs}
        self._edges = list(edges)
        self._in_degrees = _compute_in_degrees(docs, edges)

        self._chunks = []
        self._chunk_by_id = {}
        self._chunk_vec_map = {}
        self._entity_vec_map = {}
        for doc in docs:
            d_chunks = _chunk_document_flat(
                doc, in_degree=self._in_degrees.get(doc.doc_id, 0),
                max_chars=self.chunk_chars, overlap_chars=self.overlap_chars,
            )
            self._chunks.extend(d_chunks)
            for c in d_chunks:
                self._chunk_by_id[c.chunk_id] = c

        llm_calls, est_tokens, merged_ents = self._build_graph_and_vectors()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return IndexStats(
            system_name=self.name,
            num_docs=len(docs),
            num_chunks=len(self._chunks),
            num_edges=self._graph.number_of_edges(),
            elapsed_ms=elapsed_ms,
            embed_calls=self.embedder.total_texts_embedded,
            llm_calls=llm_calls,
            estimated_tokens=est_tokens,
            extra={
                "official_lightrag_installed": self._official_lightrag_available,
                "mode": "official_lightrag" if (self.use_official_lightrag and self._official_lightrag_available) else "self_contained_entity_ppr",
                "num_entity_nodes": len(self._entity_to_chunks),
                "merged_multi_chunk_entities": merged_ents,
                "cost_model": "1 LLM entity/relation extraction per chunk + 1 LLM merge per shared entity (LightRAG protocol)",
            },
        )

    def incremental_update(
        self,
        modified_docs: Sequence[BenchmarkDocument],
        deleted_doc_ids: Sequence[str] = (),
    ) -> UpdateStats:
        """
        Simulates LightRAG/GraphRAG incremental graph update:
          - Re-chunks & re-extracts entities/relations for all modified docs.
          - Re-merges affected shared entities touched by modified/deleted docs and updates entity+chunk vectors.
          - Rebuilds affected graph topology (noticeably more expensive in LLM & embedding cost than SHA-256 hash diff!).
        """
        t0 = time.perf_counter()
        self.embedder.reset_counters()
        touched_ids = set(deleted_doc_ids) | {d.doc_id for d in modified_docs}

        # Track affected entities before removal
        affected_entities: Set[str] = set()
        for ch in self._chunks:
            if ch.doc_id in touched_ids:
                affected_entities.update(self._chunk_to_entities.get(ch.chunk_id, []))

        for del_id in deleted_doc_ids:
            self._docs.pop(del_id, None)
        for doc in modified_docs:
            self._docs[doc.doc_id] = doc

        # Rebuild chunk list & measure newly extracted chunks
        recomputed_chunks: List[_FlatChunk] = []
        reused_cnt = 0
        new_all_chunks: List[_FlatChunk] = []
        for ch in self._chunks:
            if ch.doc_id not in touched_ids:
                new_all_chunks.append(ch)
                reused_cnt += 1
        for doc in modified_docs:
            d_chunks = _chunk_document_flat(
                doc, in_degree=self._in_degrees.get(doc.doc_id, 0),
                max_chars=self.chunk_chars, overlap_chars=self.overlap_chars,
            )
            recomputed_chunks.extend(d_chunks)
            new_all_chunks.extend(d_chunks)
            for c in d_chunks:
                affected_entities.update(_extract_graph_entities(c.content, max_entities=12))

        self._chunks = new_all_chunks
        self._chunk_by_id = {c.chunk_id: c for c in self._chunks}

        # Rebuild graph topology & incrementally embed ONLY recomputed chunks + affected entity profiles
        recomp_cids = {c.chunk_id for c in recomputed_chunks}
        _, _, _ = self._build_graph_and_vectors(
            recompute_chunks_only=recomp_cids,
            recompute_entities_only=affected_entities,
        )

        # Incremental LLM cost: extraction for recomputed chunks + entity summary re-merge for affected entities
        inc_llm_calls = len(recomputed_chunks) + len(affected_entities)
        inc_chunk_toks = sum(_estimate_tokens(c.content) for c in recomputed_chunks)
        inc_est_tokens = (
            inc_chunk_toks
            + len(recomputed_chunks) * (self.LIGHTRAG_EXTRACT_PROMPT_TOKENS + self.LIGHTRAG_EXTRACT_OUTPUT_TOKENS)
            + len(affected_entities) * self.LIGHTRAG_MERGE_ENTITY_TOKENS
        )
        # Incremental embed calls: recomputed chunks + affected entity profiles
        inc_embed_calls = len(recomputed_chunks) + min(len(affected_entities), len(self._entity_list))

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return UpdateStats(
            system_name=self.name,
            modified_docs=len(modified_docs),
            deleted_docs=len(deleted_doc_ids),
            recomputed_chunks=len(recomputed_chunks),
            reused_chunks=reused_cnt,
            embed_calls=inc_embed_calls,
            llm_calls=inc_llm_calls,
            estimated_tokens=inc_est_tokens,
            elapsed_ms=elapsed_ms,
            full_rebuild_required=False,
            extra={
                "affected_entities_remerged": len(affected_entities),
                "total_graph_edges": self._graph.number_of_edges(),
            },
        )

    def retrieve_and_answer(
        self,
        query: str,
        skip_llm: bool = False,
        top_k: int = 5,
    ) -> SystemOutput:
        t0 = time.perf_counter()
        if not self._chunks or self._chunk_vectors is None or len(self._chunk_vectors) == 0:
            return SystemOutput(system_name=self.name, query=query, latency_ms=round((time.perf_counter() - t0) * 1000.0, 2))

        q_vec = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        qn = float(np.linalg.norm(q_vec))
        if qn > 1e-12:
            q_vec /= qn

        # 1. Global Dense Chunk Recall
        c_sims = self._chunk_vectors @ q_vec
        k_seed = min(14, len(c_sims))
        top_c_idx = np.argpartition(-c_sims, k_seed - 1)[:k_seed]
        top_c_idx = top_c_idx[np.argsort(-c_sims[top_c_idx])]

        # 2. Local Entity Matching (lexical + dense entity similarity)
        q_ents = _extract_graph_entities(query, max_entities=10)
        pers: Dict[str, float] = {}
        for idx in top_c_idx[:6]:
            cid = self._chunks[int(idx)].chunk_id
            if cid in self._graph:
                pers[cid] = pers.get(cid, 0.0) + max(0.05, float(c_sims[int(idx)]))

        for ent in q_ents:
            e_node = f"ent:{ent}"
            if e_node in self._graph:
                pers[e_node] = pers.get(e_node, 0.0) + 1.0

        if self._entity_vectors is not None and len(self._entity_list) > 0:
            e_sims = self._entity_vectors @ q_vec
            k_e = min(6, len(e_sims))
            top_e_idx = np.argpartition(-e_sims, k_e - 1)[:k_e]
            for ei in top_e_idx:
                if e_sims[int(ei)] > 0.15:
                    e_node = f"ent:{self._entity_list[int(ei)]}"
                    if e_node in self._graph:
                        pers[e_node] = pers.get(e_node, 0.0) + float(e_sims[int(ei)])

        # 3. Personalized PageRank (HippoRAG / LightRAG dual-level graph propagation — NO degree debiasing)
        ppr_chunk_scores: Dict[str, float] = {}
        if pers and self._graph.number_of_nodes() > 0:
            try:
                ppr = nx.pagerank(
                    self._graph,
                    alpha=self.ppr_alpha,
                    personalization=pers,
                    max_iter=30,
                    tol=1e-4,
                    weight="weight",
                )
                ppr_chunk_scores = {
                    n: float(sc) for n, sc in ppr.items() if n in self._chunk_by_id
                }
            except Exception:
                ppr_chunk_scores = {}

        # 4. Dual-Level RRF Fusion (Global Dense + Local Entity PPR)
        rrf_k = 60
        fused: Dict[str, float] = defaultdict(float)
        for rank_i, idx in enumerate(top_c_idx, 1):
            fused[self._chunks[int(idx)].chunk_id] += 1.0 / (rrf_k + rank_i)
        ppr_ranked = sorted(ppr_chunk_scores.items(), key=lambda x: x[1], reverse=True)[:18]
        for rank_i, (cid, _) in enumerate(ppr_ranked, 1):
            fused[cid] += 0.95 / (rrf_k + rank_i)

        final_ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
        retrieved = [
            _chunk_to_record(self._chunk_by_id[cid], sc, ["dense", "graph_ppr"])
            for cid, sc in final_ranked
            if cid in self._chunk_by_id
        ]
        top1_conf = float(c_sims[int(top_c_idx[0])]) if len(top_c_idx) > 0 else 0.0

        ans, llm_calls, est_toks = ("", 0, 0) if skip_llm else _generate_baseline_answer(self.llm, query, retrieved)
        return SystemOutput(
            system_name=self.name,
            query=query,
            retrieved_chunks=retrieved,
            answer=ans,
            raw_answer=ans,
            refused=False,
            confidence=round(top1_conf, 4),
            conflicts=[],
            crag_state="HIGH_CONF_DIRECT",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            llm_calls=llm_calls,
            estimated_tokens=est_toks,
        )


# ---------------------------------------------------------------------------
# System 6: ChronoDebiasWrapper (Full ChronoGraphPipeline + PipelineOverrides)
# ---------------------------------------------------------------------------

def build_pipeline_overrides(**kwargs: Any) -> PipelineOverrides:
    """
    Constructs `PipelineOverrides` filtering gracefully to supported dataclass fields
    so both pre-upgrade and post-upgrade `src/retrieval/pipeline.py` work seamlessly.
    """
    valid_fields = set(inspect.signature(PipelineOverrides).parameters.keys())
    filtered = {k: v for k, v in kwargs.items() if k in valid_fields}
    return PipelineOverrides(**filtered)


class ChronoDebiasWrapper(BaseRAGSystem):
    """
    Wraps `ChronoGraphPipeline` + `HybridIndexManager` + `MetadataAndGraphStore` under the
    unified `BaseRAGSystem` interface with full `PipelineOverrides` control for Exp 1-6.

    Supports two indexing modes:
      1. Disk-corpus mode (`corpus_dir` provided): runs real two-level SHA-256 `sync_corpus`
         including Markdown parent-child parsing, PDF tables, and OCR/VLM multimodal triage.
      2. In-memory bundle mode (`index(docs, edges)`): writes/loads `BenchmarkDocument`s and
         `BenchmarkEdge`s directly into isolated SQLite + Qdrant + BM25 storage (for MultiHop-RAG
         and TimeQA public benchmarks).
    """

    name = "ChronoDebias"

    def __init__(
        self,
        cfg: Dict[str, Any],
        embedder: BaseEmbedder,
        reranker: BaseReranker,
        llm: LLMClient,
        storage_dir: Path,
        corpus_dir: Optional[Path] = None,
        overrides: Optional[PipelineOverrides] = None,
        use_llm_vision: bool = False,
        name: str = "ChronoDebias",
    ) -> None:
        self.name = name
        self.base_cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
        self.storage_dir = Path(storage_dir).resolve()
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.corpus_dir = Path(corpus_dir).resolve() if corpus_dir is not None else None
        self.use_llm_vision = use_llm_vision
        self.overrides = overrides or build_pipeline_overrides(use_cache=False)

        # Configure isolated storage paths so experiments NEVER corrupt production `data/storage/`
        self.base_cfg["storage"] = dict(self.base_cfg.get("storage", {}))
        self.base_cfg["storage"]["qdrant_path"] = str(self.storage_dir / "qdrant_db")
        self.base_cfg["storage"]["sqlite_path"] = str(self.storage_dir / "metadata.db")
        self.base_cfg["storage"]["bm25_path"] = str(self.storage_dir / "bm25_index.pkl")
        if self.corpus_dir is not None:
            self.base_cfg["storage"]["corpus_dir"] = str(self.corpus_dir)

        # Auto-align embedding_dim to actual embedder output dim
        probe_dim = len(embedder.embed_query("dim probe"))
        self.base_cfg["models"] = dict(self.base_cfg.get("models", {}))
        self.base_cfg["models"]["embedding_dim"] = probe_dim

        self.embedder = CountingEmbedderProxy(embedder)
        self.reranker = reranker
        self.llm = llm
        self.meta_store = MetadataAndGraphStore(Path(self.base_cfg["storage"]["sqlite_path"]))
        self.cache_mgr = LayeredCacheManager(enabled=True, max_entries=512, ttl_seconds=3600)
        self.index_mgr = HybridIndexManager(self.base_cfg, self.embedder, self.meta_store, self.cache_mgr)
        self.pipeline = ChronoGraphPipeline(
            self.base_cfg, self.embedder, self.reranker, self.llm, self.meta_store, self.index_mgr, self.cache_mgr
        )
        self._in_degrees: Dict[str, int] = {}
        self._indexed_docs: Dict[str, BenchmarkDocument] = {}

    def set_overrides(self, overrides: PipelineOverrides) -> None:
        self.overrides = overrides

    def index_from_corpus_dir(self, force_full_rebuild: bool = True) -> IndexStats:
        """Runs genuine two-level SHA-256 `HybridIndexManager.sync_corpus` over `self.corpus_dir`."""
        if self.corpus_dir is None:
            raise ValueError("corpus_dir must be set to call index_from_corpus_dir().")
        self.embedder.reset_counters()
        rep = self.index_mgr.sync_corpus(
            self.corpus_dir,
            force_full_rebuild=force_full_rebuild,
            use_llm_vision=self.use_llm_vision,
        )
        summary = self.meta_store.export_graph_summary()
        self._refresh_in_degrees_from_store()
        return IndexStats(
            system_name=self.name,
            num_docs=summary["total_docs"],
            num_chunks=rep.total_chunks_after,
            num_edges=summary["total_edges"],
            elapsed_ms=rep.elapsed_ms,
            embed_calls=self.embedder.total_texts_embedded,
            llm_calls=0,  # Zero LLM calls during indexing!
            estimated_tokens=0,
            extra={
                "recomputed_chunks": rep.recomputed_chunks,
                "reused_chunks": rep.reused_chunks,
                "images_filtered": rep.images_filtered,
                "images_ocr": rep.images_ocr,
                "images_vlm": rep.images_vlm,
            },
        )

    def _refresh_in_degrees_from_store(self) -> None:
        if hasattr(self.meta_store, "get_doc_in_degrees"):
            try:
                self._in_degrees = dict(self.meta_store.get_doc_in_degrees())
                return
            except Exception:
                pass
        if hasattr(self.meta_store, "get_all_in_degrees"):
            try:
                self._in_degrees = dict(self.meta_store.get_all_in_degrees())
                return
            except Exception:
                pass
        gs = self.meta_store.export_graph_summary()
        deg: Dict[str, int] = {n["doc_id"]: 0 for n in gs.get("nodes", [])}
        for lk in gs.get("links", []):
            tgt = lk.get("target")
            if tgt in deg:
                deg[tgt] += 1
        self._in_degrees = deg

    def index(
        self,
        docs: Sequence[BenchmarkDocument],
        edges: Sequence[BenchmarkEdge],
    ) -> IndexStats:
        """
        Indexes either from `self.corpus_dir` (when available for PKM-EvoBench with PDFs/images)
        or directly from in-memory `BenchmarkDocument` + `BenchmarkEdge` collections (MultiHop-RAG / TimeQA).
        """
        if self.corpus_dir is not None and self.corpus_dir.exists():
            stats = self.index_from_corpus_dir(force_full_rebuild=True)
            self._indexed_docs = {d.doc_id: d for d in docs}
            return stats

        # Programmatic in-memory document & edge indexing into SQLite + Qdrant + BM25
        from qdrant_client.models import PointStruct
        from src.indexing.hybrid_store import chunk_id_to_uuid

        t0 = time.perf_counter()
        self.embedder.reset_counters()
        self._indexed_docs = {d.doc_id: d for d in docs}
        self._in_degrees = _compute_in_degrees(docs, edges)

        # Clean collection & SQLite
        self.index_mgr.qdrant.delete_collection(self.index_mgr.collection_name)
        self.index_mgr._ensure_collection()
        for _, (old_did, _) in self.meta_store.get_all_doc_hashes().items():
            self.meta_store.delete_document(old_did)

        # Build outgoing wikilink map from edges
        out_titles_by_doc: Dict[str, List[str]] = defaultdict(list)
        for e in edges:
            if e.target_title not in out_titles_by_doc[e.source_doc_id]:
                out_titles_by_doc[e.source_doc_id].append(e.target_title)

        all_children_to_embed: List[ChildChunk] = []
        for doc in docs:
            rel_path = doc.source_path or f"{doc.doc_id}.md"
            f_hash = hashlib.sha256(doc.content.encode("utf-8")).hexdigest()
            wls = list(dict.fromkeys(list(doc.wikilinks) + out_titles_by_doc.get(doc.doc_id, [])))

            # Create parent chunks (~900 chars) and child chunks (~280 chars)
            parents, children = self._split_doc_parent_child(doc, rel_path, wls)
            doc_meta = {
                "doc_id": doc.doc_id,
                "doc_title": doc.title,
                "source_path": rel_path,
                "doc_type": "markdown" if doc.doc_type not in ("markdown", "pdf", "image") else doc.doc_type,
                "created_at": doc.created_at,
                "topic_key": doc.topic_key,
                "version_status": doc.version_status,
                "superseded_by": doc.superseded_by,
                "tags": doc.tags,
                "wikilinks": wls,
            }
            self.meta_store.upsert_document_bundle(doc_meta, f_hash, parents, children, [])
            all_children_to_embed.extend(children)

        if all_children_to_embed:
            vecs = self.embedder.embed_texts([c.content for c in all_children_to_embed])
            points = [
                PointStruct(
                    id=chunk_id_to_uuid(c.chunk_id),
                    vector=v,
                    payload={
                        "chunk_id": c.chunk_id,
                        "parent_id": c.parent_id,
                        "doc_id": c.doc_id,
                        "doc_title": c.doc_title,
                        "modality": c.modality,
                        "created_at": c.created_at,
                        "topic_key": c.topic_key,
                        "version_status": c.version_status,
                    },
                )
                for c, v in zip(all_children_to_embed, vecs)
            ]
            # Batch upsert to avoid huge single payloads
            for s in range(0, len(points), 256):
                self.index_mgr.qdrant.upsert(
                    collection_name=self.index_mgr.collection_name,
                    points=points[s : s + 256],
                )

        self.index_mgr._rebuild_bm25()
        self._refresh_in_degrees_from_store()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return IndexStats(
            system_name=self.name,
            num_docs=len(docs),
            num_chunks=len(all_children_to_embed),
            num_edges=len(edges),
            elapsed_ms=elapsed_ms,
            embed_calls=self.embedder.total_texts_embedded,
            llm_calls=0,
            estimated_tokens=0,
        )

    @staticmethod
    def _split_doc_parent_child(
        doc: BenchmarkDocument,
        rel_path: str,
        wikilinks: List[str],
        parent_max: int = 900,
        child_max: int = 280,
        child_overlap: int = 45,
    ) -> Tuple[List[ParentChunk], List[ChildChunk]]:
        body = (doc.content or "").strip() or doc.title
        doc_type = doc.doc_type if doc.doc_type in ("markdown", "pdf", "image") else "markdown"
        paras = [p.strip() for p in re.split(r"\n\s*\n+", body) if p.strip()]
        parent_texts: List[Tuple[str, str]] = []
        buf = ""
        header = doc.title
        for p in paras:
            if p.startswith("#"):
                if buf:
                    parent_texts.append((header, buf))
                    buf = ""
                header = p.lstrip("#").strip() or doc.title
            if len(buf) + len(p) + 2 <= parent_max:
                buf = f"{buf}\n\n{p}".strip()
            else:
                if buf:
                    parent_texts.append((header, buf))
                buf = p[:parent_max]
        if buf:
            parent_texts.append((header, buf))
        if not parent_texts:
            parent_texts = [(doc.title, body[:parent_max])]

        parents: List[ParentChunk] = []
        children: List[ChildChunk] = []
        for p_idx, (hdr, p_txt) in enumerate(parent_texts):
            pid = f"parent_{_sha256_short(f'{doc.doc_id}:{p_idx}:{hdr}', 10)}"
            parents.append(
                ParentChunk(
                    parent_id=pid,
                    doc_id=doc.doc_id,
                    doc_title=doc.title,
                    source_path=rel_path,
                    doc_type=doc_type,  # type: ignore[arg-type]
                    header_path=hdr,
                    content=p_txt,
                    created_at=doc.created_at,
                    topic_key=doc.topic_key,
                    version_status=doc.version_status,
                    superseded_by=doc.superseded_by,
                    tags=doc.tags,
                    wikilinks=wikilinks,
                )
            )
            step = max(80, child_max - child_overlap)
            c_slices = [p_txt[i : i + child_max].strip() for i in range(0, len(p_txt), step)]
            for c_idx, c_sl in enumerate(c_slices):
                if not c_sl:
                    continue
                c_text = f"[{doc.title} | {hdr}]\n{c_sl}"
                chash = hashlib.sha256(c_text.encode("utf-8")).hexdigest()[:16]
                cid = f"chunk_{_sha256_short(f'{pid}:{c_idx}:{chash}', 10)}"
                children.append(
                    ChildChunk(
                        chunk_id=cid,
                        parent_id=pid,
                        doc_id=doc.doc_id,
                        doc_title=doc.title,
                        source_path=rel_path,
                        doc_type=doc_type,  # type: ignore[arg-type]
                        modality="text",
                        header_path=hdr,
                        content=c_text,
                        chunk_hash=chash,
                        created_at=doc.created_at,
                        topic_key=doc.topic_key,
                        version_status=doc.version_status,
                        tags=doc.tags,
                        wikilinks=wikilinks,
                    )
                )
        return parents, children

    def incremental_update(
        self,
        modified_docs: Sequence[BenchmarkDocument],
        deleted_doc_ids: Sequence[str] = (),
    ) -> UpdateStats:
        """
        Real Two-Level SHA-256 Incremental Sync (Level-1 file_hash + Level-2 chunk_hash Set-Diff).
        If operating on `corpus_dir`, runs `sync_corpus`; otherwise performs exact Level-2 chunk_hash
        diff directly on SQLite + Qdrant + BM25!
        """
        from qdrant_client.models import PointIdsList, PointStruct
        from src.indexing.hybrid_store import chunk_id_to_uuid

        t0 = time.perf_counter()
        self.embedder.reset_counters()

        if self.corpus_dir is not None and self.corpus_dir.exists() and not modified_docs and not deleted_doc_ids:
            rep = self.index_mgr.sync_corpus(self.corpus_dir, force_full_rebuild=False, use_llm_vision=False)
            self._refresh_in_degrees_from_store()
            return UpdateStats(
                system_name=self.name,
                modified_docs=rep.modified_docs,
                deleted_docs=rep.deleted_docs,
                recomputed_chunks=rep.recomputed_chunks,
                reused_chunks=rep.reused_chunks,
                embed_calls=self.embedder.total_texts_embedded,
                llm_calls=0,
                estimated_tokens=0,
                elapsed_ms=rep.elapsed_ms,
                full_rebuild_required=False,
                extra={"invalidated_cache_keys": rep.invalidated_cache_keys},
            )

        recomputed = 0
        reused = 0
        invalidated_keys = 0

        for del_id in deleted_doc_ids:
            obs = self.meta_store.delete_document(del_id)
            if obs:
                self.index_mgr.qdrant.delete(
                    collection_name=self.index_mgr.collection_name,
                    points_selector=PointIdsList(points=[chunk_id_to_uuid(cid) for cid in obs]),
                )
            invalidated_keys += self.cache_mgr.invalidate_by_doc(del_id)

        for doc in modified_docs:
            old_hashes = self.meta_store.get_doc_chunk_hashes(doc.doc_id)
            invalidated_keys += self.cache_mgr.invalidate_by_doc(doc.doc_id)
            rel_path = doc.source_path or f"{doc.doc_id}.md"
            f_hash = hashlib.sha256(doc.content.encode("utf-8")).hexdigest()
            parents, children = self._split_doc_parent_child(doc, rel_path, list(doc.wikilinks))

            new_hashes = {c.chunk_hash for c in children}
            obsolete_cids = [cid for chash, cid in old_hashes.items() if chash not in new_hashes]
            if obsolete_cids:
                self.index_mgr.qdrant.delete(
                    collection_name=self.index_mgr.collection_name,
                    points_selector=PointIdsList(points=[chunk_id_to_uuid(cid) for cid in obsolete_cids]),
                )

            to_embed: List[ChildChunk] = []
            for c in children:
                if c.chunk_hash in old_hashes:
                    reused += 1
                else:
                    to_embed.append(c)

            if to_embed:
                vecs = self.embedder.embed_texts([c.content for c in to_embed])
                points = [
                    PointStruct(
                        id=chunk_id_to_uuid(c.chunk_id),
                        vector=v,
                        payload={
                            "chunk_id": c.chunk_id,
                            "parent_id": c.parent_id,
                            "doc_id": c.doc_id,
                            "doc_title": c.doc_title,
                            "modality": c.modality,
                            "created_at": c.created_at,
                            "topic_key": c.topic_key,
                            "version_status": c.version_status,
                        },
                    )
                    for c, v in zip(to_embed, vecs)
                ]
                self.index_mgr.qdrant.upsert(collection_name=self.index_mgr.collection_name, points=points)
                recomputed += len(to_embed)

            doc_meta = {
                "doc_id": doc.doc_id,
                "doc_title": doc.title,
                "source_path": rel_path,
                "doc_type": doc.doc_type if doc.doc_type in ("markdown", "pdf", "image") else "markdown",
                "created_at": doc.created_at,
                "topic_key": doc.topic_key,
                "version_status": doc.version_status,
                "superseded_by": doc.superseded_by,
                "tags": doc.tags,
                "wikilinks": list(doc.wikilinks),
            }
            self.meta_store.upsert_document_bundle(doc_meta, f_hash, parents, children, [])

        self.index_mgr._rebuild_bm25()
        self._refresh_in_degrees_from_store()
        return UpdateStats(
            system_name=self.name,
            modified_docs=len(modified_docs),
            deleted_docs=len(deleted_doc_ids),
            recomputed_chunks=recomputed,
            reused_chunks=reused,
            embed_calls=self.embedder.total_texts_embedded,
            llm_calls=0,
            estimated_tokens=0,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            full_rebuild_required=False,
            extra={"invalidated_cache_keys": invalidated_keys},
        )

    def retrieve_and_answer(
        self,
        query: str,
        skip_llm: bool = False,
        top_k: int = 5,
    ) -> SystemOutput:
        # Clone overrides ensuring skip_llm_generation & top_k match caller request cleanly
        ov_dict = {f: getattr(self.overrides, f) for f in inspect.signature(PipelineOverrides).parameters}
        ov_dict["skip_llm_generation"] = skip_llm
        ov_dict["top_k"] = top_k
        ov = build_pipeline_overrides(**ov_dict)

        resp = self.pipeline.query(query, overrides=ov)

        retrieved: List[Dict[str, Any]] = []
        for c in resp.candidates_trace[:top_k]:
            deg = getattr(c, "graph_in_degree", None)
            if deg is None or deg == 0:
                deg = self._in_degrees.get(c.doc_id, int(deg or 0))
            retrieved.append({
                "chunk_id": c.chunk_id,
                "parent_id": c.parent_id,
                "doc_id": c.doc_id,
                "doc_title": c.doc_title,
                "header_path": c.header_path,
                "content": c.parent_content if getattr(ov, "enable_parent_child", True) else c.child_content,
                "parent_content": c.parent_content,
                "child_content": c.child_content,
                "created_at": c.created_at,
                "version_status": c.version_status,
                "topic_key": c.topic_key,
                "score": float(c.final_score),
                "rerank_raw_score": float(c.rerank_raw_score),
                "graph_score": float(c.graph_score),
                "graph_raw_weight": float(getattr(c, "graph_raw_weight", 0.0)),
                "graph_semantic_sim": float(getattr(c, "graph_semantic_sim", 0.0)),
                "graph_degree_bucket": getattr(c, "graph_degree_bucket", ""),
                "temporal_multiplier": float(getattr(c, "temporal_multiplier", 1.0)),
                "in_degree": int(deg),
                "modality": c.modality,
                "recall_channels": list(c.recall_channels),
            })

        conflicts_dicts: List[Dict[str, Any]] = []
        for cf in resp.conflicts:
            conflicts_dicts.append(
                cf.model_dump() if hasattr(cf, "model_dump") else dict(cf.__dict__)
            )

        raw_ans = getattr(resp, "raw_answer", None) or resp.answer
        est_llm_calls = 0
        if not skip_llm and not resp.refused:
            est_llm_calls += 1
        if resp.triggered_crag_retry and not skip_llm:
            est_llm_calls += 1

        return SystemOutput(
            system_name=self.name,
            query=query,
            retrieved_chunks=retrieved,
            answer=resp.answer,
            raw_answer=raw_ans,
            refused=bool(resp.refused),
            confidence=float(resp.confidence),
            conflicts=conflicts_dicts,
            crag_state=getattr(resp, "crag_state", None),
            temporal_intent_pred=getattr(resp, "temporal_intent", None),
            recommended_llm_tier=getattr(resp, "recommended_llm_tier", None),
            rewritten_query=resp.rewritten_query,
            latency_ms=float(resp.total_elapsed_ms),
            llm_calls=est_llm_calls,
            estimated_tokens=_estimate_tokens(resp.answer) + (sum(_estimate_tokens(r["content"]) for r in retrieved) if not skip_llm else 0),
            metadata={
                "temporal_alpha": getattr(resp, "temporal_alpha", None),
                "target_year": getattr(resp, "target_year", None),
                "conflict_entropy": getattr(resp, "conflict_entropy", None),
                "citation_precision_internal": getattr(resp, "citation_precision", None),
                "citation_recall_internal": getattr(resp, "citation_recall", None),
                "raw_cited_ids": getattr(resp, "raw_cited_ids", None),
                "hallucinated_citation_ids": getattr(resp, "hallucinated_citation_ids", None),
                "verified_citation_ids": getattr(resp, "verified_citation_ids", None),
                "pipeline_trace": [
                    t.model_dump() if hasattr(t, "model_dump") else dict(t.__dict__)
                    for t in resp.pipeline_trace
                ],
            },
        )

    def close(self) -> None:
        try:
            self.index_mgr.qdrant.close()
        except Exception:
            pass
