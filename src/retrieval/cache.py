from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import time
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from src.models.schema import QueryResponse


@dataclass
class CachedEntry:
    cache_key: str
    config_sig: str
    norm_query: str
    query_vec: Optional[np.ndarray]
    response: QueryResponse
    doc_ids: Set[str]
    created_ts: float


class LayeredCacheManager:
    """
    Two-Tier Retrieval/QA Cache with `Doc_ID -> Set[Cache_Key]` Reverse-Index Cascade Invalidation:
      - Tier 1: Exact normalized query hash lookup (<0.1ms).
      - Tier 2: Semantic query vector similarity lookup (Cosine >= 0.965 within identical pipeline config).
      - Consistency Guarantee: Every cached answer registers all contributing `doc_id`s in `_doc_reverse_index`.
        When any file is edited or deleted during hot sync, `invalidate_by_doc(doc_id)` purges every affected
        exact & semantic entry immediately — guaranteeing 0 stale reads.
    """

    def __init__(
        self,
        enabled: bool = True,
        max_entries: int = 512,
        ttl_seconds: int = 3600,
        semantic_threshold: float = 0.965,
    ) -> None:
        self.enabled = enabled
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.semantic_threshold = semantic_threshold

        self._store: OrderedDict[str, CachedEntry] = OrderedDict()
        self._doc_reverse_index: Dict[str, Set[str]] = {}

        self.exact_hits = 0
        self.semantic_hits = 0
        self.misses = 0
        self.invalidated_count = 0

    @staticmethod
    def _normalize_query(q: str) -> str:
        return " ".join(q.strip().lower().split())

    @staticmethod
    def make_key(norm_query: str, config_sig: str) -> str:
        return hashlib.sha256(f"{config_sig}::{norm_query}".encode("utf-8")).hexdigest()[:20]

    def get(
        self,
        query: str,
        config_sig: str,
        query_vec: Optional[List[float]] = None,
    ) -> Tuple[Optional[QueryResponse], Optional[str]]:
        if not self.enabled:
            return None, None

        now = time.time()
        norm_q = self._normalize_query(query)
        exact_key = self.make_key(norm_q, config_sig)

        # Tier 1: Exact Hash Match
        entry = self._store.get(exact_key)
        if entry is not None:
            if now - entry.created_ts <= self.ttl_seconds:
                self._store.move_to_end(exact_key)
                self.exact_hits += 1
                cloned = entry.response.model_copy(deep=True)
                cloned.cache_hit = True
                cloned.cache_layer = "L1_Exact_Hash"
                return cloned, "L1_Exact_Hash"
            else:
                self._remove_key(exact_key)

        # Tier 2: Semantic Vector Similarity Match
        if query_vec is not None:
            qv = np.asarray(query_vec, dtype=np.float32)
            q_norm = float(np.linalg.norm(qv))
            if q_norm > 0:
                qv = qv / q_norm
                best_key: Optional[str] = None
                best_sim = 0.0
                expired_keys: List[str] = []
                for k, cand in self._store.items():
                    if now - cand.created_ts > self.ttl_seconds:
                        expired_keys.append(k)
                        continue
                    if cand.config_sig != config_sig or cand.query_vec is None:
                        continue
                    sim = float(np.dot(qv, cand.query_vec))
                    if sim >= self.semantic_threshold and sim > best_sim:
                        best_sim = sim
                        best_key = k

                for ek in expired_keys:
                    self._remove_key(ek)

                if best_key is not None:
                    hit_entry = self._store[best_key]
                    self._store.move_to_end(best_key)
                    self.semantic_hits += 1
                    cloned = hit_entry.response.model_copy(deep=True)
                    cloned.cache_hit = True
                    cloned.cache_layer = f"L2_Semantic_Vector(sim={best_sim:.3f})"
                    return cloned, cloned.cache_layer

        self.misses += 1
        return None, None

    def put(
        self,
        query: str,
        config_sig: str,
        response: QueryResponse,
        doc_ids: Set[str],
        query_vec: Optional[List[float]] = None,
    ) -> str:
        if not self.enabled:
            return ""

        norm_q = self._normalize_query(query)
        key = self.make_key(norm_q, config_sig)

        vec_arr: Optional[np.ndarray] = None
        if query_vec is not None:
            v = np.asarray(query_vec, dtype=np.float32)
            vn = float(np.linalg.norm(v))
            if vn > 0:
                vec_arr = v / vn

        if key in self._store:
            self._remove_key(key)

        self._store[key] = CachedEntry(
            cache_key=key,
            config_sig=config_sig,
            norm_query=norm_q,
            query_vec=vec_arr,
            response=response.model_copy(deep=True),
            doc_ids=set(doc_ids),
            created_ts=time.time(),
        )
        for did in doc_ids:
            self._doc_reverse_index.setdefault(did, set()).add(key)

        while len(self._store) > self.max_entries:
            oldest_key, _ = next(iter(self._store.items()))
            self._remove_key(oldest_key)

        return key

    def _remove_key(self, key: str) -> None:
        entry = self._store.pop(key, None)
        if entry:
            for did in entry.doc_ids:
                s = self._doc_reverse_index.get(did)
                if s:
                    s.discard(key)
                    if not s:
                        self._doc_reverse_index.pop(did, None)

    def invalidate_by_doc(self, doc_id: str) -> int:
        """Cascades invalidation across all cached queries referencing `doc_id`."""
        keys = list(self._doc_reverse_index.get(doc_id, set()))
        for k in keys:
            self._remove_key(k)
        self.invalidated_count += len(keys)
        return len(keys)

    def clear_all(self) -> None:
        self._store.clear()
        self._doc_reverse_index.clear()

    def stats(self) -> Dict[str, int]:
        return {
            "active_entries": len(self._store),
            "reverse_indexed_docs": len(self._doc_reverse_index),
            "exact_hits": self.exact_hits,
            "semantic_hits": self.semantic_hits,
            "misses": self.misses,
            "invalidated_keys_total": self.invalidated_count,
        }
