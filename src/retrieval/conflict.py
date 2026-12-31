from __future__ import annotations

from datetime import date, datetime
import math
import re
from typing import Dict, List, Optional

from src.indexing.hash_store import MetadataAndGraphStore
from src.models.schema import ConflictAlert, RetrievalCandidate

EVOLUTION_KEYWORDS = (
    "废弃", "弃用", "迁移", "替换", "升级", "改为", "重构", "下调", "收紧", "修正", "淘汰", "切换至", "取代"
)


def parse_iso_date(d_str: str) -> date:
    try:
        return datetime.strptime(d_str[:10], "%Y-%m-%d").date()
    except Exception:
        return date(2026, 1, 1)


class TemporalConflictEngine:
    """
    Time-Aware Scoring & Cross-Period Knowledge Conflict Detector for Personal Knowledge Bases:
      1. `apply_temporal_scores`: Combines Cross-Encoder relevance with exponential recency boost and
         deprecation penalty so newer valid notes rank above obsolete early notes.
      2. `detect_conflicts`: Identifies pairs of notes under the same `topic_key` (or high entity overlap)
         spanning different dates where architecture choices, configurations, or parameters evolved/changed.
    """

    def __init__(
        self,
        alpha: float = 0.16,
        half_life_days: float = 240.0,
        reference_date: str = "2026-05-15",
    ) -> None:
        self.alpha = alpha
        self.half_life_days = max(30.0, half_life_days)
        self.ref_date = parse_iso_date(reference_date)

    def apply_temporal_scores(
        self,
        candidates: List[RetrievalCandidate],
        enable_temporal: bool = True,
    ) -> List[RetrievalCandidate]:
        for c in candidates:
            if not enable_temporal:
                c.temporal_boost = 0.0
                c.final_score = round(c.rerank_raw_score, 4)
                continue

            d = parse_iso_date(c.created_at)
            age_days = max(0, (self.ref_date - d).days)
            recency = math.exp(-math.log(2.0) * (age_days / self.half_life_days))
            status_adj = -0.09 if c.version_status == "deprecated" else 0.0
            t_boost = self.alpha * recency + status_adj
            c.temporal_boost = round(t_boost, 4)
            # Blend relevance (1 - alpha) with recency boost while gating by base relevance so irrelevant fresh docs don't jump up
            relevance_gate = min(1.0, max(0.15, c.rerank_raw_score / 0.35))
            blended = (1.0 - self.alpha * 0.5) * c.rerank_raw_score + (t_boost * relevance_gate)
            c.final_score = round(max(0.0, blended), 4)

        candidates.sort(key=lambda x: x.final_score, reverse=True)
        return candidates

    def detect_conflicts(
        self,
        top_candidates: List[RetrievalCandidate],
        meta_store: Optional[MetadataAndGraphStore] = None,
    ) -> List[ConflictAlert]:
        if not top_candidates:
            return []

        # Group candidates by topic_key
        by_topic: Dict[str, List[RetrievalCandidate]] = {}
        for c in top_candidates:
            if c.topic_key:
                by_topic.setdefault(c.topic_key, []).append(c)

        # If a top candidate has a topic_key, also inspect if an older/newer peer exists in meta_store
        # (e.g., if only the old or only the new note entered Top-5, check for its counterpart!)
        if meta_store is not None:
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

        alerts: List[ConflictAlert] = []
        for tk, group in by_topic.items():
            # Deduplicate by doc_id keeping highest-ranked chunk per doc
            doc_map: Dict[str, RetrievalCandidate] = {}
            for item in group:
                if item.doc_id not in doc_map:
                    doc_map[item.doc_id] = item
            if len(doc_map) < 2:
                continue

            ordered_docs = sorted(doc_map.values(), key=lambda x: parse_iso_date(x.created_at))
            older = ordered_docs[0]
            newer = ordered_docs[-1]
            day_gap = (parse_iso_date(newer.created_at) - parse_iso_date(older.created_at)).days
            if day_gap < 14:
                continue

            combined_newer_text = f"{newer.doc_title} {newer.parent_content}"
            has_evolution_cue = (
                older.version_status == "deprecated"
                or any(kw in combined_newer_text for kw in EVOLUTION_KEYWORDS)
            )
            if not has_evolution_cue:
                continue

            matched_kws = [kw for kw in EVOLUTION_KEYWORDS if kw in combined_newer_text][:3]
            reason_parts = []
            if older.version_status == "deprecated":
                reason_parts.append(f"早期笔记({older.created_at})已标记为 deprecated")
            if matched_kws:
                reason_parts.append(f"新版笔记({newer.created_at})包含演进变更语义({'/'.join(matched_kws)})")
            reason_parts.append(f"时间跨度 {day_gap} 天")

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
                )
            )

        return alerts

    @staticmethod
    def _clean_excerpt(text: str, limit: int = 150) -> str:
        one_line = re.sub(r"\s+", " ", text).strip()
        return one_line[:limit] + ("..." if len(one_line) > limit else "")
