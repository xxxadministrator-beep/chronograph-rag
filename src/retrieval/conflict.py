from __future__ import annotations

from datetime import date, datetime
import math
import re
from typing import Dict, List, Optional, Set, Tuple

from src.indexing.hash_store import MetadataAndGraphStore
from src.models.schema import ConflictAlert, RetrievalCandidate, TemporalIntentResult
from src.retrieval.graph_debias import cosine_similarity
from src.retrieval.implicit_conflict import ImplicitConflictDetector

EVOLUTION_KEYWORDS = (
    "废弃", "弃用", "迁移", "替换", "升级", "改为", "重构", "下调", "上调", "收紧", "放宽",
    "修正", "淘汰", "切换至", "切换为", "取代", "deprecated", "replaced", "migrated", "superseded",
)


def parse_iso_date(d_str: str) -> date:
    try:
        return datetime.strptime(d_str[:10], "%Y-%m-%d").date()
    except Exception:
        return date(2026, 1, 1)


def compute_conflict_entropy(
    candidates: List[RetrievalCandidate],
    conflicts: List[ConflictAlert],
) -> float:
    """
    Computes bounded information-theoretic Conflict Entropy H_conflict in [0, 1] over Top-K evidence:

        w_i = max(S_ce(q, c_i), 0.05) / sum_j max(S_ce(q, c_j), 0.05)
        pi_i = max( {P_contra(a) : a in A, c_i == a.older},
                    0.5 * I[c_i is deprecated AND an active doc co-exists in E] )
        p_stale = min(0.95, sum_i w_i * pi_i)
        H_conflict(E, A) = -p_stale * log2(p_stale) - (1 - p_stale) * log2(1 - p_stale)

    Properties:
      - H_conflict = 0.0 when no conflicts exist and all retrieved evidence agrees in status.
      - H_conflict approaches 1.0 when competing older & newer conflicting claims carry comparable
        retrieval confidence and high contradiction probability.
    """
    if not candidates:
        return 0.0

    has_active = any(c.version_status != "deprecated" for c in candidates)
    has_deprecated = any(c.version_status == "deprecated" for c in candidates)
    has_status_disagreement = has_active and has_deprecated

    older_chunk_prob: Dict[str, float] = {}
    older_title_prob: Dict[str, float] = {}
    for a in conflicts:
        p = min(1.0, max(0.0, float(a.contradiction_prob)))
        older_chunk_prob[a.older_chunk_id] = max(older_chunk_prob.get(a.older_chunk_id, 0.0), p)
        older_title_prob[a.older_doc_title] = max(older_title_prob.get(a.older_doc_title, 0.0), p)

    raw_weights = [max(float(c.rerank_raw_score), 0.05) for c in candidates]
    total_w = sum(raw_weights)
    if total_w <= 1e-12:
        return 0.0

    p_stale = 0.0
    for c, rw in zip(candidates, raw_weights):
        w_i = rw / total_w
        pi_conflict = max(
            older_chunk_prob.get(c.chunk_id, 0.0),
            older_title_prob.get(c.doc_title, 0.0),
        )
        pi_status = 0.5 if (has_status_disagreement and c.version_status == "deprecated") else 0.0
        pi_i = max(pi_conflict, pi_status)
        p_stale += w_i * pi_i

    # Fallback if a conflict alert was detected on a pair whose older chunk has not been appended yet
    if p_stale <= 1e-9 and conflicts:
        p_max = max(min(1.0, max(0.0, float(a.contradiction_prob))) for a in conflicts)
        p_stale = 0.5 * p_max

    p_stale = min(0.95, max(0.0, p_stale))
    if p_stale <= 1e-12 or p_stale >= 1.0 - 1e-12:
        return 0.0
    h = -(p_stale * math.log2(p_stale) + (1.0 - p_stale) * math.log2(1.0 - p_stale))
    return round(max(0.0, min(1.0, h)), 4)


class TemporalConflictEngine:
    """
    Temporal Intent-Gated Scoring & Explicit + Zero-Metadata Implicit Conflict Engine for ChronoDebias.

    Formal Temporal Scoring Equation:
        S_final(q, c) = S_ce(q, c) * (1 - alpha(q) + alpha(q) * exp(-lambda * delta_t(c)) * I_active(c))
    where:
      - lambda = ln(2) / half_life_days
      - delta_t(c) = max(0, (ref_date - created_at).days), with ref_date defaulting dynamically to
        the corpus maximum document date (or explicit reference_date if provided).
      - I_active(c) = 1.0 if version_status != "deprecated" else dep_penalty (default 0.55).
      - When I(q) == "historical" (alpha(q) == 0.0) and extracted target_year matches created_at.year,
        applies a target-date alignment boost (1 + historical_align_boost) with zero recency decay.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        half_life_days: float = 365.0,
        reference_date: Optional[str] = None,
        dep_penalty: float = 0.55,
        historical_align_boost: float = 0.12,
        implicit_detector: Optional[ImplicitConflictDetector] = None,
    ) -> None:
        self.alpha = float(alpha)
        self.half_life_days = max(30.0, float(half_life_days))
        self.ref_date: Optional[date] = parse_iso_date(reference_date) if reference_date else None
        self.dep_penalty = float(dep_penalty)
        self.historical_align_boost = float(historical_align_boost)
        self.implicit_detector = implicit_detector or ImplicitConflictDetector()

    def _resolve_reference_date(
        self,
        candidates: List[RetrievalCandidate],
        reference_date: Optional[str] = None,
    ) -> date:
        if reference_date:
            return parse_iso_date(reference_date)
        if self.ref_date is not None:
            return self.ref_date
        if candidates:
            return max(parse_iso_date(c.created_at) for c in candidates)
        return date.today()

    def apply_temporal_scores(
        self,
        candidates: List[RetrievalCandidate],
        enable_temporal: bool = True,
        intent_result: Optional[TemporalIntentResult] = None,
        alpha_override: Optional[float] = None,
        target_year: Optional[int] = None,
        reference_date: Optional[str] = None,
    ) -> List[RetrievalCandidate]:
        if not candidates:
            return candidates

        active_ref_date = self._resolve_reference_date(candidates, reference_date=reference_date)
        lam = math.log(2.0) / self.half_life_days

        if alpha_override is not None:
            alpha_q = float(alpha_override)
        elif intent_result is not None:
            alpha_q = float(intent_result.alpha)
        else:
            alpha_q = float(self.alpha)

        intent_label = intent_result.intent if intent_result is not None else "latest"
        eff_target_year = (
            target_year
            if target_year is not None
            else (intent_result.target_year if intent_result is not None else None)
        )
        eff_target_date = intent_result.target_date if intent_result is not None else None

        for c in candidates:
            if not enable_temporal:
                c.temporal_multiplier = 1.0
                c.temporal_boost = 0.0
                c.final_score = round(float(c.rerank_raw_score), 4)
                continue

            doc_date = parse_iso_date(c.created_at)
            delta_t = max(0, (active_ref_date - doc_date).days)
            recency = math.exp(-lam * delta_t)
            i_active = self.dep_penalty if c.version_status == "deprecated" else 1.0

            # Formal ChronoDebias temporal intent gating equation:
            # S_final(q, c) = S_ce(q, c) * (1 - alpha(q) + alpha(q) * exp(-lambda * delta_t(c)) * I_active(c))
            mult = (1.0 - alpha_q) + alpha_q * recency * i_active

            # Target-date alignment boost for historical queries (never penalizes non-matching docs)
            if intent_label == "historical":
                if eff_target_date and c.created_at[:10] == eff_target_date:
                    mult *= 1.0 + self.historical_align_boost * 1.25
                elif eff_target_year is not None and doc_date.year == eff_target_year:
                    mult *= 1.0 + self.historical_align_boost

            s_final = max(0.0, float(c.rerank_raw_score) * mult)
            c.temporal_multiplier = round(mult, 4)
            c.temporal_boost = round(s_final - float(c.rerank_raw_score), 4)
            c.final_score = round(s_final, 4)

        candidates.sort(key=lambda x: x.final_score, reverse=True)
        return candidates

    def detect_conflicts(
        self,
        top_candidates: List[RetrievalCandidate],
        meta_store: Optional[MetadataAndGraphStore] = None,
        enable_implicit_conflict: bool = True,
        allow_oracle_topic_lookup: bool = False,
        chunk_vectors: Optional[Dict[str, List[float]]] = None,
        candidate_pool: Optional[List[RetrievalCandidate]] = None,
        enable_explicit_conflict: bool = True,
    ) -> List[ConflictAlert]:
        """
        Detects cross-period knowledge conflicts via two strictly separated channels:
          1. Explicit metadata-backed channel (`conflict_type="explicit"`): groups candidates sharing
             non-empty `topic_key` when `older.version_status == "deprecated"` or evolution cues appear.
             Oracle SQLite lookup (`meta_store.get_same_topic_chunks`) is STRICTLY gated behind
             `allow_oracle_topic_lookup=True` (default False) to prevent label leakage!
          2. Zero-metadata implicit channel (`conflict_type="implicit"`): delegates to
             `ImplicitConflictDetector`, which NEVER reads `topic_key` or `version_status`.
        """
        if not top_candidates:
            return []

        alerts: List[ConflictAlert] = []
        seen_doc_pairs: Set[Tuple[str, str]] = set()
        vecs = chunk_vectors or {}

        # 1. Explicit metadata-backed conflict detection
        max_ce = max((float(c.rerank_raw_score) for c in top_candidates), default=0.0)
        rel_floor = max(0.15, 0.30 * max_ce) if max_ce > 0.0 else 0.0

        if enable_explicit_conflict:
            by_topic: Dict[str, List[RetrievalCandidate]] = {}
            for c in top_candidates:
                if c.topic_key:
                    by_topic.setdefault(c.topic_key, []).append(c)

            # Strictly gated oracle topic_key peer lookup (OFF by default to prevent label leakage!)
            if allow_oracle_topic_lookup and meta_store is not None:
                for tk, group in list(by_topic.items()):
                    seen_docs = {g.doc_id for g in group}
                    if len(seen_docs) == 1:
                        only_cand = group[0]
                        peers = meta_store.get_same_topic_chunks(tk, exclude_doc_id=only_cand.doc_id)
                        for p_child in peers[:1]:
                            parent_obj = meta_store.get_parent_by_id(p_child.parent_id)
                            group.append(
                                RetrievalCandidate(
                                    chunk_id=p_child.chunk_id,
                                    parent_id=p_child.parent_id,
                                    doc_id=p_child.doc_id,
                                    doc_title=p_child.doc_title,
                                    header_path=p_child.header_path,
                                    modality=p_child.modality,
                                    child_content=p_child.content,
                                    parent_content=parent_obj.content if parent_obj else p_child.content,
                                    created_at=p_child.created_at,
                                    topic_key=p_child.topic_key,
                                    version_status=p_child.version_status,
                                )
                            )

            for tk, group in by_topic.items():
                doc_map: Dict[str, RetrievalCandidate] = {}
                for item in group:
                    if item.doc_id not in doc_map:
                        doc_map[item.doc_id] = item
                if len(doc_map) < 2:
                    continue

                ordered_docs = sorted(doc_map.values(), key=lambda x: parse_iso_date(x.created_at))
                older = ordered_docs[0]
                newer = ordered_docs[-1]
                if rel_floor > 0.0 and max(float(older.rerank_raw_score), float(newer.rerank_raw_score)) < rel_floor:
                    continue
                day_gap = (parse_iso_date(newer.created_at) - parse_iso_date(older.created_at)).days
                if day_gap < 14:
                    continue

                combined_newer_text = f"{newer.doc_title} {newer.parent_content}".lower()
                has_evolution_cue = (
                    older.version_status == "deprecated"
                    or any(kw in combined_newer_text for kw in EVOLUTION_KEYWORDS)
                )
                if not has_evolution_cue:
                    continue

                vec_sim = None
                if older.chunk_id in vecs and newer.chunk_id in vecs:
                    vec_sim = round(cosine_similarity(vecs[older.chunk_id], vecs[newer.chunk_id]), 4)
                p_est, claims_est, _, eff_sim = self.implicit_detector.score_pair(older, newer, vec_sim=vec_sim)
                base_prob = 0.90 if older.version_status == "deprecated" else 0.72
                p_contra = round(max(base_prob, p_est), 4)

                matched_kws = [kw for kw in EVOLUTION_KEYWORDS if kw in combined_newer_text][:3]
                reason_parts = []
                if older.version_status == "deprecated":
                    reason_parts.append(f"早期笔记({older.created_at})已标记为 deprecated")
                if matched_kws:
                    reason_parts.append(f"新版笔记({newer.created_at})包含演进变更语义({'/'.join(matched_kws)})")
                reason_parts.append(f"时间跨度 {day_gap} 天")

                pair_key = tuple(sorted((older.doc_id, newer.doc_id)))
                seen_doc_pairs.add(pair_key)

                alerts.append(
                    ConflictAlert(
                        topic_key=tk,
                        older_doc_title=older.doc_title,
                        older_date=older.created_at,
                        older_chunk_id=older.chunk_id,
                        older_excerpt=self._clean_excerpt(older.parent_content),
                        newer_doc_title=newer.doc_title,
                        newer_date=newer.created_at,
                        newer_chunk_id=newer.chunk_id,
                        newer_excerpt=self._clean_excerpt(newer.parent_content),
                        conflict_reason="；".join(reason_parts),
                        conflict_type="explicit",
                        contradiction_prob=p_contra,
                        conflicting_claims=claims_est,
                        semantic_similarity=round(eff_sim, 4),
                        day_gap=day_gap,
                    )
                )

        # 2. Zero-Metadata Implicit Conflict Detection (NEVER touches topic_key or version_status)
        if enable_implicit_conflict:
            pool_map: Dict[str, RetrievalCandidate] = {}
            for c in top_candidates:
                pool_map[c.chunk_id] = c
            if candidate_pool:
                for c in candidate_pool:
                    pool_map.setdefault(c.chunk_id, c)

            chunk_to_doc = {c.chunk_id: c.doc_id for c in pool_map.values()}
            anchor_ids = {c.chunk_id for c in top_candidates}
            implicit_alerts = self.implicit_detector.detect(
                list(pool_map.values()),
                chunk_vectors=vecs,
                anchor_chunk_ids=anchor_ids,
            )
            for ia in implicit_alerts:
                d_old = chunk_to_doc.get(ia.older_chunk_id, ia.older_doc_title)
                d_new = chunk_to_doc.get(ia.newer_chunk_id, ia.newer_doc_title)
                pair_key = tuple(sorted((d_old, d_new)))
                if pair_key not in seen_doc_pairs:
                    seen_doc_pairs.add(pair_key)
                    alerts.append(ia)

        alerts.sort(key=lambda a: (a.contradiction_prob, a.day_gap), reverse=True)
        return alerts

    @staticmethod
    def _clean_excerpt(text: str, limit: int = 150) -> str:
        one_line = re.sub(r"\s+", " ", text).strip()
        return one_line[:limit] + ("..." if len(one_line) > limit else "")
