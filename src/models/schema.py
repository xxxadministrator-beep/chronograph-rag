from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class ImageAsset(BaseModel):
    image_id: str
    doc_id: str
    file_path: str
    rel_url: str
    width: int
    height: int
    route: Literal["filtered_small", "filtered_aspect", "ocr_text", "vlm_chart"]
    ocr_text: str = ""
    vlm_summary: str = ""
    caption: str = ""
    elapsed_ms: float = 0.0


class ParentChunk(BaseModel):
    parent_id: str
    doc_id: str
    doc_title: str
    source_path: str
    doc_type: Literal["markdown", "pdf", "image"]
    header_path: str
    content: str
    created_at: str = "2026-01-01"   # ISO date YYYY-MM-DD
    topic_key: str = ""              # Normalized topic cluster key for conflict detection
    version_status: str = "active"   # active | deprecated | experimental
    superseded_by: str = ""
    tags: List[str] = Field(default_factory=list)
    wikilinks: List[str] = Field(default_factory=list)
    image_refs: List[str] = Field(default_factory=list)


class ChildChunk(BaseModel):
    chunk_id: str
    parent_id: str
    doc_id: str
    doc_title: str
    source_path: str
    doc_type: Literal["markdown", "pdf", "image"]
    modality: Literal["text", "table", "image_ocr", "image_vlm"] = "text"
    header_path: str = ""
    content: str
    chunk_hash: str
    created_at: str = "2026-01-01"
    topic_key: str = ""
    version_status: str = "active"
    tags: List[str] = Field(default_factory=list)
    wikilinks: List[str] = Field(default_factory=list)
    image_url: Optional[str] = None


class RetrievalCandidate(BaseModel):
    chunk_id: str
    parent_id: str
    doc_id: str
    doc_title: str
    header_path: str = ""
    modality: str = "text"
    child_content: str
    parent_content: str
    created_at: str = "2026-01-01"
    topic_key: str = ""
    version_status: str = "active"
    tags: List[str] = Field(default_factory=list)
    wikilinks: List[str] = Field(default_factory=list)
    image_url: Optional[str] = None

    # Per-stage telemetry scores for X-Ray inspection
    dense_score: float = 0.0
    dense_rank: Optional[int] = None
    bm25_score: float = 0.0
    bm25_rank: Optional[int] = None
    graph_score: float = 0.0
    graph_raw_weight: float = 0.0
    graph_semantic_sim: float = 0.0
    graph_in_degree: int = 0
    graph_degree_bucket: str = "0"
    graph_via: Optional[str] = None
    rrf_score: float = 0.0
    rerank_raw_score: float = 0.0
    temporal_boost: float = 0.0
    temporal_multiplier: float = 1.0
    final_score: float = 0.0
    recall_channels: List[str] = Field(default_factory=list)


class TemporalIntentResult(BaseModel):
    intent: Literal["latest", "historical", "diachronic"] = "latest"
    alpha: float = 1.0
    target_year: Optional[int] = None
    target_date: Optional[str] = None
    confidence: float = 1.0
    matched_cues: List[str] = Field(default_factory=list)
    classifier_mode: Literal["deterministic", "llm"] = "deterministic"


class ConflictAlert(BaseModel):
    topic_key: str = ""
    older_doc_title: str
    older_date: str
    older_chunk_id: str
    older_excerpt: str
    newer_doc_title: str
    newer_date: str
    newer_chunk_id: str
    newer_excerpt: str
    conflict_reason: str
    conflict_type: Literal["explicit", "implicit"] = "explicit"
    contradiction_prob: float = 1.0
    conflicting_claims: str = ""
    semantic_similarity: float = 0.0
    day_gap: int = 0


class TraceStep(BaseModel):
    stage: str
    elapsed_ms: float
    detail: Dict[str, Any] = Field(default_factory=dict)


class CitationItem(BaseModel):
    chunk_id: str
    doc_id: str
    doc_title: str
    header_path: str
    created_at: str
    modality: str
    version_status: str
    score: float
    excerpt: str
    image_url: Optional[str] = None
    raw_cited_in_answer: bool = False
    verified_in_answer: bool = False


class QueryResponse(BaseModel):
    query: str
    rewritten_query: Optional[str] = None
    intent: Literal["chitchat", "knowledge_qa", "refused"] = "knowledge_qa"
    temporal_intent: Literal["latest", "historical", "diachronic"] = "latest"
    temporal_alpha: float = 1.0
    target_year: Optional[int] = None
    answer: str
    confidence: float
    conflict_entropy: float = 0.0
    crag_state: Literal[
        "HIGH_CONF_DIRECT",
        "CONFLICT_ARBITRATION",
        "LOW_CONF_REWRITE",
        "REFUSED_UNANSWERABLE",
    ] = "HIGH_CONF_DIRECT"
    recommended_llm_tier: Literal["standard", "flagship"] = "standard"
    triggered_crag_retry: bool = False
    refused: bool = False
    cache_hit: bool = False
    cache_layer: Optional[str] = None
    total_elapsed_ms: float
    raw_cited_ids: List[str] = Field(default_factory=list)
    hallucinated_citation_ids: List[str] = Field(default_factory=list)
    verified_citation_ids: List[str] = Field(default_factory=list)
    citation_precision: float = 0.0
    citation_recall: float = 0.0
    citations: List[CitationItem] = Field(default_factory=list)
    conflicts: List[ConflictAlert] = Field(default_factory=list)
    candidates_trace: List[RetrievalCandidate] = Field(default_factory=list)
    pipeline_trace: List[TraceStep] = Field(default_factory=list)


class SyncReport(BaseModel):
    scanned_files: int
    unchanged_docs: int
    added_docs: int
    modified_docs: int
    deleted_docs: int
    total_chunks_after: int
    recomputed_chunks: int
    reused_chunks: int
    invalidated_cache_keys: int
    images_filtered: int = 0
    images_ocr: int = 0
    images_vlm: int = 0
    elapsed_ms: float
