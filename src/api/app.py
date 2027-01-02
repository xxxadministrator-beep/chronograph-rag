from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from src.config import PROJECT_ROOT, load_config, resolve_path
from src.indexing.hash_store import MetadataAndGraphStore
from src.indexing.hybrid_store import HybridIndexManager
from src.models.embedder import create_embedder
from src.models.llm import LLMClient
from src.models.reranker import create_reranker
from src.retrieval.cache import LayeredCacheManager
from src.retrieval.pipeline import ChronoGraphPipeline, PipelineOverrides


class QueryRequest(BaseModel):
    query: str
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
    enable_crag_fallback: Optional[bool] = None  # Legacy alias preserved for backward compatibility
    use_cache: bool = True
    skip_llm_generation: bool = False
    top_k: int = 5


class LiveNoteEditRequest(BaseModel):
    filename: str
    append_note: str


app = FastAPI(title="ChronoDebias (ChronoGraph-RAG) Workbench API", version="2.0.0")

_STATE: Dict[str, Any] = {}


def get_system() -> Dict[str, Any]:
    if "pipeline" not in _STATE:
        cfg = load_config()
        embedder = create_embedder(cfg)
        reranker = create_reranker(cfg)
        llm = LLMClient(cfg)
        meta_store = MetadataAndGraphStore(resolve_path(cfg["storage"]["sqlite_path"]))
        cache_mgr = LayeredCacheManager(
            enabled=bool(cfg["cache"].get("enabled", True)),
            max_entries=int(cfg["cache"].get("max_entries", 512)),
            ttl_seconds=int(cfg["cache"].get("ttl_seconds", 3600)),
        )
        index_mgr = HybridIndexManager(cfg, embedder, meta_store, cache_mgr)
        # Ensure index is synced if empty
        if len(meta_store.get_all_doc_hashes()) == 0:
            index_mgr.sync_corpus(use_llm_vision=True)

        pipeline = ChronoGraphPipeline(cfg, embedder, reranker, llm, meta_store, index_mgr, cache_mgr)
        _STATE.update({
            "cfg": cfg,
            "embedder": embedder,
            "reranker": reranker,
            "llm": llm,
            "meta_store": meta_store,
            "cache_mgr": cache_mgr,
            "index_mgr": index_mgr,
            "pipeline": pipeline,
        })
    return _STATE


@app.on_event("shutdown")
def _shutdown() -> None:
    if "index_mgr" in _STATE:
        try:
            _STATE["index_mgr"].qdrant.close()
        except Exception:
            pass


@app.get("/", response_class=HTMLResponse)
def index_page() -> str:
    html_path = Path(__file__).resolve().parent / "static" / "index.html"
    return html_path.read_text(encoding="utf-8")


@app.post("/api/query")
def api_query(req: QueryRequest):
    sys_obj = get_system()
    pipeline: ChronoGraphPipeline = sys_obj["pipeline"]
    ov = PipelineOverrides(
        enable_hybrid_bm25=req.enable_hybrid_bm25,
        enable_parent_child=req.enable_parent_child,
        enable_graph_expansion=req.enable_graph_expansion,
        enable_degree_debiasing=req.enable_degree_debiasing,
        debias_gamma=req.debias_gamma,
        enable_semantic_graph_gate=req.enable_semantic_graph_gate,
        enable_rerank=req.enable_rerank,
        enable_temporal_decay=req.enable_temporal_decay,
        enable_temporal_intent_gate=req.enable_temporal_intent_gate,
        enable_implicit_conflict=req.enable_implicit_conflict,
        allow_oracle_topic_lookup=req.allow_oracle_topic_lookup,
        enable_crag_rewrite=req.enable_crag_rewrite,
        enable_crag_refusal=req.enable_crag_refusal,
        enable_crag_fallback=req.enable_crag_fallback,
        use_cache=req.use_cache,
        skip_llm_generation=req.skip_llm_generation,
        top_k=req.top_k,
    )
    return pipeline.query(req.query, overrides=ov)


@app.get("/api/graph")
def api_graph():
    sys_obj = get_system()
    meta_store: MetadataAndGraphStore = sys_obj["meta_store"]
    cache_mgr: LayeredCacheManager = sys_obj["cache_mgr"]
    embedder = sys_obj["embedder"]
    summary = meta_store.export_graph_summary()
    degree_dist = meta_store.get_degree_bucket_distribution()
    summary["degree_bucket_distribution"] = degree_dist
    summary["hub_docs"] = [
        {
            "doc_id": n["doc_id"],
            "title": n["title"],
            "in_degree": n.get("in_degree", 0),
            "degree_bucket": n.get("degree_bucket", "0"),
        }
        for n in summary.get("nodes", [])
        if int(n.get("in_degree", 0)) > 10
    ]
    summary["max_doc_date"] = meta_store.get_max_doc_date()
    summary["cache_stats"] = cache_mgr.stats()
    summary["embedder_stats"] = embedder.stats() if hasattr(embedder, "stats") else {}
    summary["reranker_name"] = sys_obj["reranker"].name
    return summary


@app.get("/api/stats")
def api_stats():
    """Returns compact graph hub-topology, degree-bucket distribution, and ChronoDebias runtime telemetry."""
    sys_obj = get_system()
    meta_store: MetadataAndGraphStore = sys_obj["meta_store"]
    cache_mgr: LayeredCacheManager = sys_obj["cache_mgr"]
    embedder = sys_obj["embedder"]
    pipeline: ChronoGraphPipeline = sys_obj["pipeline"]
    summary = meta_store.export_graph_summary()
    degree_dist = meta_store.get_degree_bucket_distribution()
    in_degrees = meta_store.get_doc_in_degrees()
    max_in_degree = max(in_degrees.values(), default=0)
    return {
        "project": "ChronoDebias",
        "version": app.version,
        "total_docs": summary["total_docs"],
        "total_parents": summary["total_parents"],
        "total_children": summary["total_children"],
        "total_edges": summary["total_edges"],
        "degree_bucket_distribution": degree_dist,
        "hub_doc_count": degree_dist.get(">10", 0),
        "max_in_degree": max_in_degree,
        "max_doc_date": meta_store.get_max_doc_date(),
        "image_route_stats": summary.get("image_route_stats", {}),
        "cache_stats": cache_mgr.stats(),
        "embedder_stats": embedder.stats() if hasattr(embedder, "stats") else {},
        "reranker_name": sys_obj["reranker"].name,
        "retrieval_defaults": {
            "debias_gamma": pipeline.default_debias_gamma,
            "enable_degree_debiasing": pipeline.default_degree_debiasing,
            "enable_semantic_graph_gate": pipeline.default_semantic_graph_gate,
            "enable_temporal_intent_gate": pipeline.default_temporal_intent_gate,
            "enable_implicit_conflict": pipeline.default_implicit_conflict,
            "allow_oracle_topic_lookup": pipeline.default_allow_oracle_topic_lookup,
            "conflict_entropy_threshold": pipeline.conflict_entropy_threshold,
            "low_confidence_threshold": pipeline.low_conf_threshold,
            "refusal_threshold": pipeline.refusal_threshold,
        },
    }


@app.post("/api/sync")
def api_sync(force_full: bool = False):
    sys_obj = get_system()
    index_mgr: HybridIndexManager = sys_obj["index_mgr"]
    return index_mgr.sync_corpus(force_full_rebuild=force_full, use_llm_vision=True)


@app.post("/api/demo_hot_edit")
def api_demo_hot_edit(req: LiveNoteEditRequest):
    """Interactive Playground endpoint: appends a live timestamped paragraph to a note and triggers 2-level Hash Hot Sync!"""
    sys_obj = get_system()
    cfg = sys_obj["cfg"]
    corpus_dir = resolve_path(cfg["storage"]["corpus_dir"])
    target = corpus_dir / "notes" / req.filename
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Note not found: {req.filename}")

    cur = target.read_text(encoding="utf-8")
    updated = cur.rstrip() + f"\n\n## 动态热更新补充记录\n{req.append_note.strip()}\n"
    target.write_text(updated, encoding="utf-8")
    index_mgr: HybridIndexManager = sys_obj["index_mgr"]
    rep = index_mgr.sync_corpus(use_llm_vision=False)
    return {"status": "ok", "sync_report": rep}


@app.get("/api/ablation")
def api_ablation():
    ab_path = PROJECT_ROOT / "data" / "eval" / "ablation_results.json"
    if not ab_path.exists():
        return {"available": False}
    data = json.loads(ab_path.read_text(encoding="utf-8"))
    data["available"] = True
    return data


@app.get("/api/images/{image_name}")
def api_image(image_name: str):
    safe_name = Path(image_name).name
    candidates = [
        PROJECT_ROOT / "data" / "corpus" / "assets" / safe_name,
        PROJECT_ROOT / "data" / "pkm_evobench" / "assets" / safe_name,
        PROJECT_ROOT / "data" / "storage" / "extracted_images" / safe_name,
        PROJECT_ROOT / "data" / "corpus" / safe_name,
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            return FileResponse(str(p))
    raise HTTPException(status_code=404, detail="Image not found")
