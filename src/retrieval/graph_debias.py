from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence
import numpy as np

from src.indexing.hash_store import MetadataAndGraphStore, classify_degree_bucket
from src.indexing.hybrid_store import HybridIndexManager
from src.models.schema import ChildChunk


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Computes cosine similarity in [-1, 1] with zero-norm safety."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def degree_debias_denominator(deg_in: int, gamma: float = 1.0) -> float:
    """
    Computes the stabilized logarithmic degree-debiasing denominator:

        D(v; gamma) = (1 + ln(1 + deg^-(v))) ^ gamma

    Why `(1 + ln(1 + deg^-(v)))^gamma` instead of raw `(ln(1 + deg^-(v)))^gamma`:
      1. Zero-degree safety: when deg^-(v) = 0, raw ln(1 + 0) = 0 causes division by zero / NaN,
         whereas 1 + ln(1 + 0) = 1.0 yields D(v; gamma) = 1.0 for every gamma >= 0.
      2. No low-degree amplification: when deg^-(v) = 1, raw ln(2) ≈ 0.693 < 1 would *amplify*
         scores by ~1.44x, whereas 1 + ln(2) ≈ 1.693 > 1.0 strictly penalizes non-zero degree.
      3. Exact un-debiased recovery: when gamma = 0.0, D(v; 0) = 1.0 for all deg^-(v) >= 0,
         recovering un-debiased graph expansion cleanly for controlled ablations.
      4. Monotonic hub suppression: for any gamma > 0, D(v; gamma) grows monotonically with
         incoming backlink degree deg^-(v), suppressing high-in-degree Hub / MOC nodes (>10)
         relative to low-degree specific target notes (1-2).
    """
    safe_deg = max(0, int(deg_in))
    safe_gamma = max(0.0, float(gamma))
    if safe_gamma == 0.0:
        return 1.0
    return float((1.0 + math.log(1.0 + safe_deg)) ** safe_gamma)


def compute_debiased_graph_score(
    edge_weight: float,
    deg_in: int,
    cosine_sim: float = 1.0,
    gamma: float = 1.0,
    enable_degree_debiasing: bool = True,
    enable_semantic_gate: bool = True,
) -> float:
    """
    Evaluates the ChronoDebias graph expansion score for one neighbor edge contribution (or summed weight):

        S_graph(q, v) = sum_{u in N(v) cap S} [ w_edge(u, v) * g_sem(q, v) / (1 + ln(1 + deg^-(v)))^gamma ]

    where:
      - g_sem(q, v) = max(0.0, cos(e_q, e_v)) if `enable_semantic_gate` is True else 1.0.
      - denominator = (1 + ln(1 + deg^-(v)))^gamma if `enable_degree_debiasing` is True else 1.0.
    """
    sem_factor = max(0.0, float(cosine_sim)) if enable_semantic_gate else 1.0
    denom = degree_debias_denominator(deg_in, gamma=gamma) if enable_degree_debiasing else 1.0
    return float(edge_weight) * sem_factor / denom


@dataclass
class GraphExpansionHit:
    chunk: ChildChunk
    graph_score: float
    raw_edge_weight: float
    semantic_sim: float
    in_degree: int
    degree_bucket: str
    debias_denominator: float
    via_desc: str


class DegreeDebiasedGraphExpander:
    """
    Degree-Debiased & Semantically Gated Bidirectional 1-Hop Graph Expander for ChronoDebias.

    Formula:
        S_graph(q, v) = sum_{u in N(v) cap S} [ w_edge(u, v) * g_sem(q, v) / (1 + ln(1 + deg^-(v)))^gamma ]

    Design guarantees:
      - Zero extra Embedder API calls: fetches stored chunk embeddings e_v directly from Qdrant via
        `index_manager.get_chunk_vectors(...)` in a single batched point retrieval call.
      - Graceful fallback: if Qdrant vectors are unavailable for a chunk (or query_vec is None),
        semantic gate falls back cleanly to 1.0 without crashing.
      - Strict single-variable ablation support:
          * `enable_degree_debiasing` (bool) & `debias_gamma` (float, default 1.0)
          * `enable_semantic_graph_gate` (bool, default True)
          * `allow_oracle_topic_lookup` (bool, default False — prevents topic_key metadata leakage)
    """

    def __init__(
        self,
        meta_store: MetadataAndGraphStore,
        index_manager: Optional[HybridIndexManager] = None,
        default_gamma: float = 1.0,
        enable_degree_debiasing: bool = True,
        enable_semantic_graph_gate: bool = True,
    ) -> None:
        self.meta_store = meta_store
        self.index_manager = index_manager
        self.default_gamma = float(default_gamma)
        self.default_degree_debiasing = bool(enable_degree_debiasing)
        self.default_semantic_gate = bool(enable_semantic_graph_gate)

    def expand(
        self,
        seed_doc_ids: List[str],
        query_vec: Optional[List[float]] = None,
        max_neighbors: int = 6,
        chunks_per_neighbor: int = 2,
        enable_degree_debiasing: Optional[bool] = None,
        debias_gamma: Optional[float] = None,
        enable_semantic_graph_gate: Optional[bool] = None,
        allow_oracle_topic_lookup: bool = False,
    ) -> List[GraphExpansionHit]:
        if not seed_doc_ids:
            return []

        use_debias = self.default_degree_debiasing if enable_degree_debiasing is None else bool(enable_degree_debiasing)
        gamma = self.default_gamma if debias_gamma is None else float(debias_gamma)
        use_sem_gate = (
            self.default_semantic_gate if enable_semantic_graph_gate is None else bool(enable_semantic_graph_gate)
        )

        edge_cands = self.meta_store.get_1hop_edge_candidates(
            seed_doc_ids=seed_doc_ids,
            include_topic_peers=allow_oracle_topic_lookup,
        )
        if not edge_cands:
            return []

        # Collect candidate chunks for every 1-hop neighbor doc so we can batch-fetch stored Qdrant vectors once
        doc_chunks_map: Dict[str, List[ChildChunk]] = {}
        all_chunk_ids: List[str] = []
        fetch_limit = max(chunks_per_neighbor * 3, 6) if use_sem_gate else max(chunks_per_neighbor, 2)
        for doc_id in edge_cands.keys():
            c_list = self.meta_store.get_children_by_doc_id(doc_id, limit=fetch_limit)
            if c_list:
                doc_chunks_map[doc_id] = c_list
                all_chunk_ids.extend(c.chunk_id for c in c_list)

        chunk_vecs: Dict[str, List[float]] = {}
        if use_sem_gate and query_vec and self.index_manager is not None and all_chunk_ids:
            chunk_vecs = self.index_manager.get_chunk_vectors(all_chunk_ids)

        scored_docs: List[tuple[float, str, List[GraphExpansionHit]]] = []

        for doc_id, info in edge_cands.items():
            chunks = doc_chunks_map.get(doc_id)
            if not chunks:
                continue

            deg_in = int(info["in_degree"])
            bucket = str(info.get("degree_bucket") or classify_degree_bucket(deg_in))
            via_desc = str(info["best_via_desc"])
            edges = info["edges"]
            raw_edge_sum = sum(float(e["weight"]) for e in edges)
            denom = degree_debias_denominator(deg_in, gamma=gamma) if use_debias else 1.0

            # Score each chunk of neighbor doc v using exact S_graph(q, v)
            chunk_hits: List[GraphExpansionHit] = []
            for sub_i, ch in enumerate(chunks):
                if use_sem_gate and query_vec and ch.chunk_id in chunk_vecs:
                    sem_sim = max(0.0, cosine_similarity(query_vec, chunk_vecs[ch.chunk_id]))
                    has_vec = True
                else:
                    # Graceful fallback when semantic gate is disabled OR vector is missing from Qdrant
                    sem_sim = 1.0
                    has_vec = False

                # Sum across all seed edges u in N(v) cap S
                score = sum(
                    compute_debiased_graph_score(
                        edge_weight=float(e["weight"]),
                        deg_in=deg_in,
                        cosine_sim=sem_sim,
                        gamma=gamma,
                        enable_degree_debiasing=use_debias,
                        enable_semantic_gate=(use_sem_gate and has_vec),
                    )
                    for e in edges
                )
                # Mild rank tie-breaker across chunks within the same document when semantic gate is off
                if not (use_sem_gate and has_vec):
                    score = score * (1.0 - 0.08 * sub_i)

                chunk_hits.append(
                    GraphExpansionHit(
                        chunk=ch,
                        graph_score=round(score, 6),
                        raw_edge_weight=round(raw_edge_sum, 6),
                        semantic_sim=round(sem_sim, 4),
                        in_degree=deg_in,
                        degree_bucket=bucket,
                        debias_denominator=round(denom, 6),
                        via_desc=via_desc,
                    )
                )

            if use_sem_gate and query_vec:
                chunk_hits.sort(key=lambda h: h.graph_score, reverse=True)

            top_doc_hits = chunk_hits[:chunks_per_neighbor]
            doc_best_score = top_doc_hits[0].graph_score if top_doc_hits else 0.0
            scored_docs.append((doc_best_score, doc_id, top_doc_hits))

        # Rank neighbor documents by S_graph(q, v) descending and emit top max_neighbors documents
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        final_hits: List[GraphExpansionHit] = []
        for _, _, hits in scored_docs[:max_neighbors]:
            final_hits.extend(hits)

        final_hits.sort(key=lambda h: h.graph_score, reverse=True)
        return final_hits
