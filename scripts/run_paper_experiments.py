"""
Unified Publication Experiment Runner (Exp 1 - Exp 6) for ChronoDebias (IP&M / KBS).

Supports:
  --exp 1,2,3,4,5,6
  --dataset pkm_evobench|multihop_rag|timeqa
  --mode retrieval_only|e2e|smoke
  --embedder ollama|hf|hash_smoke
  --reranker onnx|lexical
  --output-dir data/eval/paper_results

Experiments:
  Exp 1 (RQ1): Main comparison across 5 external baselines + ChronoDebias + paired t/Wilcoxon tests.
  Exp 2 (RQ2): Clean single-variable ablation (Full vs 7 single-component ablations; zero cache bias).
  Exp 3 (RQ3): Degree-bucketed Hit@1 & Hub-FPR@5 + gamma sweep in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0].
  Exp 4 (RQ4): Temporal 4-subset breakdown (Explicit / Implicit / Historical / Diachronic) + Implicit F1.
  Exp 5 (RQ5): 10%-50% incremental evolution efficiency (ChronoDebias vs NaiveDense vs GraphRAGLite) +
               conflict-triggered dynamic LLM routing Pareto analysis.
  Exp 6 (RQ6): Automated failure taxonomy extractor + curated Case Study JSON exporter.

Also exports publication-ready LaTeX tables (`table_exp1_main.tex`, `table_exp2_ablation.tex`,
`table_exp3_hub_bias.tex`, `table_exp4_temporal.tex`, `table_exp5_efficiency.tex`,
`table_exp6_error_taxonomy.tex`) inside `<output-dir>/tables/`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.baselines import (
    BM25PlusReranker,
    BaseRAGSystem,
    ChronoDebiasWrapper,
    DiskCachedEmbedder,
    GraphRAGLiteBaseline,
    HashingDenseEmbedder,
    MemoizedRerankerProxy,
    NaiveDenseRAG,
    RecencyWeightedRAG,
    StandardCRAG,
    SystemOutput,
    build_pipeline_overrides,
)
from benchmarks.eval_metrics import (
    DEGREE_BUCKETS,
    aggregate_metrics,
    compare_systems_significance,
    evaluate_single_query,
)
from benchmarks.human_eval import stratified_sample_items
from benchmarks.judge import HeterogeneousJudge
from benchmarks.loaders import BenchmarkBundle, BenchmarkDocument, load_benchmark
from src.config import load_config
from src.models.embedder import BaseEmbedder, OllamaEmbedder, OpenAICompatEmbedder
from src.models.llm import LLMClient
from src.models.reranker import BaseReranker, LexicalCoverageReranker, OnnxCrossEncoderReranker


# ---------------------------------------------------------------------------
# Embedder, Reranker & Hardware Helpers
# ---------------------------------------------------------------------------

class HuggingFaceSentenceEmbedder(BaseEmbedder):
    """Optional HuggingFace SentenceTransformers dense embedder (`--embedder hf`)."""

    def __init__(self, model_name: str = "BAAI/bge-m3") -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Install it (`pip install sentence-transformers`) "
                "or use `--embedder ollama` / `--embedder hash_smoke`."
            ) from exc
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [v.astype(np.float32).tolist() for v in vecs]


class OfflineDeterministicLLMClient(LLMClient):
    """
    Zero-network deterministic LLM stub used strictly when `--mode retrieval_only` or `--mode smoke`
    (`skip_llm=True`), preventing 500ms+ localhost TCP connection-refused timeouts during CRAG rewrite.
    """

    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__(cfg)

    def rewrite_query_for_crag(self, query: str, low_conf_titles: List[str] | None = None) -> str:
        from benchmarks.baselines import _deterministic_query_rewrite
        return _deterministic_query_rewrite(query)

    def chat(self, system_prompt: str, user_prompt: str, max_tokens: int = 550, temperature: float = 0.15) -> str:
        return ""


def build_embedder(
    embedder_kind: str,
    cfg: Dict[str, Any],
    cache_dir: Optional[Path] = None,
    use_disk_cache: bool = True,
) -> Tuple[BaseEmbedder, str]:
    kind = embedder_kind.strip().lower()
    if kind == "hash_smoke":
        return HashingDenseEmbedder(dim=256), "HashingDenseEmbedder(256d, deterministic_smoke)"
    if kind == "hf":
        model_id = os.environ.get("HF_EMBED_MODEL", "BAAI/bge-m3")
        inner: BaseEmbedder = HuggingFaceSentenceEmbedder(model_id)
        label = f"HuggingFace:{model_id}"
    elif kind == "openai_compat":
        api_base = os.environ.get("EMBED_API_BASE", "https://api.siliconflow.cn/v1")
        api_key = os.environ.get("EMBED_API_KEY", "")
        model = os.environ.get("EMBED_MODEL", cfg["models"].get("embedding_model", "BAAI/bge-m3"))
        inner = OpenAICompatEmbedder(api_base, api_key, model)
        label = f"OpenAICompat:{model}"
    else:
        url = cfg["models"].get("ollama_base_url", "http://127.0.0.1:11434")
        model = cfg["models"].get("embedding_model", "bge-m3")
        inner = OllamaEmbedder(base_url=url, model=model, cache_size=16384, batch_size=32)
        label = f"Ollama:{model}"

    if use_disk_cache and cache_dir is not None:
        safe_tag = label.replace(":", "_").replace("/", "_")
        return DiskCachedEmbedder(inner, cache_dir / f"embed_{safe_tag}.sqlite", model_tag=label), label
    return inner, label


def build_reranker(
    reranker_kind: str,
    cfg: Dict[str, Any],
    cache_dir: Optional[Path] = None,
    memoize: bool = False,
) -> Tuple[BaseReranker, str]:
    kind = reranker_kind.strip().lower()
    if kind == "lexical":
        r: BaseReranker = LexicalCoverageReranker()
        label = r.name
    else:
        try:
            r = OnnxCrossEncoderReranker(
                repo_id=cfg["models"].get("reranker_model_repo", "Xenova/bge-reranker-base")
            )
            label = f"{r.name} ({r.active_provider})"
        except Exception as exc:
            print(f"[WARN] ONNX reranker unavailable ({exc}); falling back to LexicalCoverageReranker.", flush=True)
            r = LexicalCoverageReranker()
            label = f"{r.name} (fallback)"

    if memoize and kind != "lexical":
        db_path = (cache_dir / f"rerank_{r.name}.sqlite") if cache_dir is not None else None
        return MemoizedRerankerProxy(r, cache_db=db_path), label
    return r, label


def detect_hardware() -> Dict[str, str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            return {
                "accelerator": parts[0],
                "vram": parts[1] if len(parts) > 1 else "unknown",
                "driver": parts[2] if len(parts) > 2 else "unknown",
            }
    except Exception:
        pass
    return {"accelerator": "CPU / Local Host", "vram": "N/A", "driver": "local"}


def unload_ollama_model(ollama_url: str, model_tag: Optional[str]) -> None:
    if not model_tag:
        return
    try:
        import httpx
        httpx.post(
            f"{ollama_url.rstrip('/')}/api/generate",
            json={"model": model_tag, "prompt": "", "keep_alive": 0, "stream": False},
            timeout=20.0,
        )
        time.sleep(1.0)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Core System Evaluation Loop
# ---------------------------------------------------------------------------

def evaluate_system_on_qa(
    system: BaseRAGSystem,
    qa_dicts: Sequence[Dict[str, Any]],
    doc_in_degrees: Dict[str, int],
    skip_llm: bool = True,
    top_k: int = 5,
    judge: Optional[HeterogeneousJudge] = None,
    warmup_query: Optional[str] = None,
    collect_raw_outputs: bool = False,
) -> Dict[str, Any]:
    """
    Runs a single system on all `qa_dicts` with NO cache contamination.
    Optionally executes 1 warmup query first so cold-start JIT/page-cache latency does not skew item #1.
    """
    if warmup_query:
        try:
            _ = system.retrieve_and_answer(warmup_query, skip_llm=True, top_k=top_k)
        except Exception:
            pass

    per_query_metrics: List[Dict[str, Any]] = []
    raw_outputs: Dict[str, Dict[str, Any]] = {}
    judge_records: List[Dict[str, Any]] = []

    t_all = time.perf_counter()
    for idx, item in enumerate(qa_dicts, 1):
        out: SystemOutput = system.retrieve_and_answer(
            item["query"], skip_llm=skip_llm, top_k=top_k
        )
        out_dict = out.to_dict()
        rec = evaluate_single_query(
            qa_item=item,
            system_output=out_dict,
            doc_in_degrees=doc_in_degrees,
            top_k=top_k,
            eval_e2e=(not skip_llm),
        )
        rec["confidence"] = round(float(out.confidence), 4)
        rec["recommended_llm_tier"] = out.recommended_llm_tier
        rec["retrieved_doc_titles"] = [str(c.get("doc_title", "")) for c in out.retrieved_chunks[:top_k]]
        rec["retrieved_doc_degrees"] = [int(c.get("in_degree", 0)) for c in out.retrieved_chunks[:top_k]]

        # Optional Heterogeneous External Judge on answerable E2E items
        if (not skip_llm) and judge is not None and not item.get("expect_refusal", False) and not out.refused:
            j_res = judge.evaluate_item(
                query=item["query"],
                answer=out.answer,
                contexts=out.retrieved_chunks[:top_k],
                temporal_intent=str(item.get("temporal_intent", "none")),
                reference_answer=str(item.get("reference_answer", "")),
                expected_keywords=item.get("expected_keywords", []),
                forbidden_keywords=item.get("forbidden_keywords", []),
            )
            judge_records.append(j_res)
            rec["judge"] = {
                "valid": j_res.get("valid"),
                "faithfulness": j_res.get("faithfulness"),
                "answer_relevancy": j_res.get("answer_relevancy"),
                "context_precision": j_res.get("context_precision"),
                "temporal_correctness": j_res.get("temporal_correctness"),
            }

        per_query_metrics.append(rec)
        if collect_raw_outputs:
            raw_outputs[str(item["id"])] = out_dict
        if len(qa_dicts) >= 120 and idx % 120 == 0 and idx < len(qa_dicts):
            print(
                f"    ... [{system.name}] {idx}/{len(qa_dicts)} queries ({time.perf_counter() - t_all:.1f}s)",
                flush=True,
            )

    summary = aggregate_metrics(per_query_metrics, eval_e2e=(not skip_llm))
    if judge_records:
        summary["heterogeneous_judge"] = HeterogeneousJudge.aggregate_judgments(judge_records)
    summary["wall_time_s"] = round(time.perf_counter() - t_all, 2)

    return {
        "system_name": system.name,
        "summary": summary,
        "per_query": per_query_metrics,
        "raw_outputs": raw_outputs if collect_raw_outputs else {},
    }


def _full_chronodebias_overrides(
    *,
    debias_gamma: float = 1.0,
    enable_degree_debiasing: bool = True,
    enable_semantic_graph_gate: bool = True,
    enable_rerank: bool = True,
    enable_temporal_decay: bool = True,
    enable_temporal_intent_gate: bool = True,
    enable_implicit_conflict: bool = True,
    enable_crag_rewrite: bool = True,
    enable_crag_refusal: bool = True,
    enable_graph_expansion: bool = True,
    enable_hybrid_bm25: bool = True,
    enable_parent_child: bool = True,
    allow_oracle_topic_lookup: bool = False,
) -> Any:
    return build_pipeline_overrides(
        enable_hybrid_bm25=enable_hybrid_bm25,
        enable_parent_child=enable_parent_child,
        enable_graph_expansion=enable_graph_expansion,
        enable_degree_debiasing=enable_degree_debiasing,
        debias_gamma=debias_gamma,
        enable_semantic_graph_gate=enable_semantic_graph_gate,
        enable_rerank=enable_rerank,
        enable_temporal_decay=enable_temporal_decay,
        enable_temporal_intent_gate=enable_temporal_intent_gate,
        enable_implicit_conflict=enable_implicit_conflict,
        allow_oracle_topic_lookup=allow_oracle_topic_lookup,
        enable_crag_rewrite=enable_crag_rewrite,
        enable_crag_refusal=enable_crag_refusal,
        enable_crag_fallback=(enable_crag_rewrite or enable_crag_refusal),
        use_cache=False,  # STRICT: zero cache contamination across experiments!
        skip_llm_generation=True,
        top_k=5,
    )


# ---------------------------------------------------------------------------
# Exp 1 (RQ1): Main Baseline Comparison + Statistical Significance
# ---------------------------------------------------------------------------

def run_exp1_main_comparison(
    bundle: BenchmarkBundle,
    qa_dicts: List[Dict[str, Any]],
    doc_in_degrees: Dict[str, int],
    baselines: Dict[str, BaseRAGSystem],
    chronodebias: ChronoDebiasWrapper,
    skip_llm: bool,
    judge: Optional[HeterogeneousJudge],
) -> Dict[str, Any]:
    print("\n=== [Exp 1 / RQ1] Main Comparison: 5 External Baselines vs ChronoDebias ===", flush=True)
    chronodebias.set_overrides(_full_chronodebias_overrides())

    all_systems: List[Tuple[str, BaseRAGSystem]] = list(baselines.items()) + [("ChronoDebias", chronodebias)]
    warmup_q = qa_dicts[0]["query"] if qa_dicts else None

    system_results: Dict[str, Any] = {}
    raw_outputs_by_sys: Dict[str, Dict[str, Any]] = {}

    for sys_name, sys_obj in all_systems:
        res = evaluate_system_on_qa(
            system=sys_obj,
            qa_dicts=qa_dicts,
            doc_in_degrees=doc_in_degrees,
            skip_llm=skip_llm,
            top_k=5,
            judge=judge,
            warmup_query=warmup_q,
            collect_raw_outputs=True,
        )
        s = res["summary"]
        print(
            f"  [{sys_name:<18}] Hit@1={s['hit_at_1']*100:5.1f}% | Hit@5={s['hit_at_5']*100:5.1f}% | "
            f"MRR@5={s['mrr_at_5']:.4f} | MH-Full@5={s['multihop_full_recall_at_5']*100:5.1f}% | "
            f"Hub-FPR={s['hub_fp_ratio']*100:5.1f}% | ImpConf-F1={s['implicit_conflict_f1']:.3f} | "
            f"Abs-F1={s['abstention_f1']:.3f} | Avg={s['avg_latency_ms']:.1f}ms",
            flush=True,
        )
        system_results[sys_name] = {
            "summary": s,
            "per_query": res["per_query"],
        }
        raw_outputs_by_sys[sys_name] = res["raw_outputs"]

    # Paired t-test & Wilcoxon signed-rank test: ChronoDebias vs each external baseline
    sig_metrics = ["hit_at_1", "hit_at_5", "mrr_at_5", "hub_fp_ratio", "temporal_retrieval_acc", "multihop_full_recall_at_5"]
    if not skip_llm:
        sig_metrics.extend(["answer_temporal_acc", "citation_precision", "citation_recall"])

    cd_pq = system_results["ChronoDebias"]["per_query"]
    significance: Dict[str, Any] = {}
    for b_name in baselines:
        significance[b_name] = compare_systems_significance(
            cd_pq, system_results[b_name]["per_query"], metrics=sig_metrics
        )

    return {
        "experiment": "Exp1_Main_Comparison",
        "dataset": bundle.name,
        "n_queries": len(qa_dicts),
        "skip_llm": skip_llm,
        "systems": system_results,
        "significance_chronodebias_vs_baselines": significance,
        "raw_system_outputs": raw_outputs_by_sys,
    }


# ---------------------------------------------------------------------------
# Exp 2 (RQ2): Clean Single-Variable Ablation Study
# ---------------------------------------------------------------------------

def run_exp2_ablation(
    bundle: BenchmarkBundle,
    qa_dicts: List[Dict[str, Any]],
    doc_in_degrees: Dict[str, int],
    chronodebias: ChronoDebiasWrapper,
    skip_llm: bool,
    judge: Optional[HeterogeneousJudge],
) -> Dict[str, Any]:
    print("\n=== [Exp 2 / RQ2] Clean Single-Variable Ablation Study (Zero Cache, Zero Confounders) ===", flush=True)
    variants = [
        ("Full_ChronoDebias", "Full ChronoDebias", _full_chronodebias_overrides()),
        ("wo_Degree_Debiasing", "w/o Degree-Debiasing ($\\gamma=0$)", _full_chronodebias_overrides(enable_degree_debiasing=False, debias_gamma=0.0)),
        ("wo_Semantic_Gate", "w/o Semantic Gate", _full_chronodebias_overrides(enable_semantic_graph_gate=False)),
        ("wo_Cross_Encoder", "w/o Cross-Encoder Rerank", _full_chronodebias_overrides(enable_rerank=False)),
        ("wo_Temporal_Intent_Gate", "w/o Temporal Intent Gate", _full_chronodebias_overrides(enable_temporal_intent_gate=False)),
        ("wo_Implicit_Conflict", "w/o Implicit Conflict Detector", _full_chronodebias_overrides(enable_implicit_conflict=False)),
        ("wo_CRAG_Rewrite", "w/o CRAG Rewrite", _full_chronodebias_overrides(enable_crag_rewrite=False)),
        ("wo_CRAG_Refusal", "w/o CRAG Refusal", _full_chronodebias_overrides(enable_crag_refusal=False)),
    ]

    warmup_q = qa_dicts[0]["query"] if qa_dicts else None
    results: Dict[str, Any] = {}
    order: List[str] = []

    for v_id, v_label, ov in variants:
        order.append(v_id)
        chronodebias.set_overrides(ov)
        res = evaluate_system_on_qa(
            system=chronodebias,
            qa_dicts=qa_dicts,
            doc_in_degrees=doc_in_degrees,
            skip_llm=skip_llm,
            top_k=5,
            judge=judge,
            warmup_query=warmup_q,
            collect_raw_outputs=False,
        )
        s = res["summary"]
        print(
            f"  [{v_id:<24}] Hit@1={s['hit_at_1']*100:5.1f}% | Hit@5={s['hit_at_5']*100:5.1f}% | "
            f"MRR@5={s['mrr_at_5']:.4f} | Hub-FPR={s['hub_fp_ratio']*100:5.1f}% | "
            f"Hist={s['historical_retrieval_acc']*100:5.1f}% | ImpF1={s['implicit_conflict_f1']:.3f} | "
            f"AbsF1={s['abstention_f1']:.3f} | Avg={s['avg_latency_ms']:.1f}ms",
            flush=True,
        )
        results[v_id] = {
            "label": v_label,
            "summary": s,
            "per_query": res["per_query"],
        }

    # Significance of Full vs each single-variable ablation
    full_pq = results["Full_ChronoDebias"]["per_query"]
    sig_metrics = ["hit_at_1", "hit_at_5", "mrr_at_5", "hub_fp_ratio", "temporal_retrieval_acc"]
    significance: Dict[str, Any] = {}
    for v_id in order:
        if v_id == "Full_ChronoDebias":
            continue
        significance[v_id] = compare_systems_significance(full_pq, results[v_id]["per_query"], metrics=sig_metrics)

    # Restore full overrides
    chronodebias.set_overrides(_full_chronodebias_overrides())
    return {
        "experiment": "Exp2_Single_Variable_Ablation",
        "dataset": bundle.name,
        "n_queries": len(qa_dicts),
        "skip_llm": skip_llm,
        "variant_order": order,
        "variants": results,
        "significance_full_vs_ablated": significance,
    }


# ---------------------------------------------------------------------------
# Exp 3 (RQ3): Degree-Bucketed Hub-Bias & Gamma Hyperparameter Sweep
# ---------------------------------------------------------------------------

def run_exp3_hub_bias(
    bundle: BenchmarkBundle,
    qa_dicts: List[Dict[str, Any]],
    doc_in_degrees: Dict[str, int],
    baselines: Dict[str, BaseRAGSystem],
    chronodebias: ChronoDebiasWrapper,
    exp1_cache: Optional[Dict[str, Any]] = None,
    exp2_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    print("\n=== [Exp 3 / RQ3] Hub-Bias Degree-Bucket Analysis & Gamma Sweep ===", flush=True)
    gammas = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    warmup_q = qa_dicts[0]["query"] if qa_dicts else None

    gamma_sweep: List[Dict[str, Any]] = []
    gamma_per_query: Dict[str, List[Dict[str, Any]]] = {}

    for g in gammas:
        res: Optional[Dict[str, Any]] = None
        if abs(g - 1.0) < 1e-6 and exp1_cache and exp1_cache.get("skip_llm") and "ChronoDebias" in exp1_cache.get("systems", {}):
            res = exp1_cache["systems"]["ChronoDebias"]
        elif abs(g - 0.0) < 1e-6 and exp2_cache and exp2_cache.get("skip_llm") and "wo_Degree_Debiasing" in exp2_cache.get("variants", {}):
            res = exp2_cache["variants"]["wo_Degree_Debiasing"]

        if res is None:
            ov = _full_chronodebias_overrides(
                enable_degree_debiasing=(g > 0.0),
                debias_gamma=g,
            )
            chronodebias.set_overrides(ov)
            res = evaluate_system_on_qa(
                system=chronodebias,
                qa_dicts=qa_dicts,
                doc_in_degrees=doc_in_degrees,
                skip_llm=True,
                top_k=5,
                warmup_query=warmup_q,
            )
        s = res["summary"]
        print(
            f"  [gamma={g:4.2f}] Hit@1={s['hit_at_1']*100:5.1f}% | Hit@5={s['hit_at_5']*100:5.1f}% | "
            f"MH-Full@5={s['multihop_full_recall_at_5']*100:5.1f}% | Hub-FPR={s['hub_fp_ratio']*100:5.1f}% | "
            f"Deg(1-2)={s['degree_buckets']['1-2']['hit_at_1']*100:5.1f}% | Deg(>10)={s['degree_buckets']['>10']['hit_at_1']*100:5.1f}%",
            flush=True,
        )
        gamma_sweep.append({
            "gamma": g,
            "hit_at_1": s["hit_at_1"],
            "hit_at_5": s["hit_at_5"],
            "mrr_at_5": s["mrr_at_5"],
            "multihop_full_recall_at_5": s["multihop_full_recall_at_5"],
            "hub_fp_ratio": s["hub_fp_ratio"],
            "degree_buckets": s["degree_buckets"],
        })
        gamma_per_query[f"{g:.2f}"] = res["per_query"]

    # Degree-bucket comparison across systems
    bucket_comparison: Dict[str, Any] = {}
    for ref_name in ("NaiveDenseRAG", "GraphRAGLite"):
        if exp1_cache and ref_name in exp1_cache.get("systems", {}):
            s = exp1_cache["systems"][ref_name]["summary"]
        elif ref_name in baselines:
            s = evaluate_system_on_qa(
                baselines[ref_name], qa_dicts, doc_in_degrees, skip_llm=True, top_k=5
            )["summary"]
        else:
            continue
        bucket_comparison[ref_name] = {
            "overall_hit_at_1": s["hit_at_1"],
            "overall_hub_fp_ratio": s["hub_fp_ratio"],
            "degree_buckets": s["degree_buckets"],
        }

    # Add gamma=0.0 (Un-debiased) and gamma=1.0 (ChronoDebias)
    g0 = next(x for x in gamma_sweep if abs(x["gamma"] - 0.0) < 1e-6)
    g1 = next(x for x in gamma_sweep if abs(x["gamma"] - 1.0) < 1e-6)
    bucket_comparison["ChronoDebias_gamma0"] = {
        "overall_hit_at_1": g0["hit_at_1"],
        "overall_hub_fp_ratio": g0["hub_fp_ratio"],
        "degree_buckets": g0["degree_buckets"],
    }
    bucket_comparison["ChronoDebias_gamma1"] = {
        "overall_hit_at_1": g1["hit_at_1"],
        "overall_hub_fp_ratio": g1["hub_fp_ratio"],
        "degree_buckets": g1["degree_buckets"],
    }

    sig_g1_vs_g0 = compare_systems_significance(
        gamma_per_query["1.00"],
        gamma_per_query["0.00"],
        metrics=["hit_at_1", "hit_at_5", "mrr_at_5", "hub_fp_ratio"],
    )

    chronodebias.set_overrides(_full_chronodebias_overrides())
    return {
        "experiment": "Exp3_Hub_Bias_And_Gamma_Sweep",
        "dataset": bundle.name,
        "n_queries": len(qa_dicts),
        "gamma_sweep": gamma_sweep,
        "degree_bucket_comparison": bucket_comparison,
        "significance_gamma1_vs_gamma0": sig_g1_vs_g0,
    }


# ---------------------------------------------------------------------------
# Exp 4 (RQ4): Temporal 4-Subset Breakdown (Explicit/Implicit/Historical/Diachronic)
# ---------------------------------------------------------------------------

def run_exp4_temporal_robustness(
    bundle: BenchmarkBundle,
    qa_dicts: List[Dict[str, Any]],
    doc_in_degrees: Dict[str, int],
    baselines: Dict[str, BaseRAGSystem],
    chronodebias: ChronoDebiasWrapper,
    skip_llm: bool,
    exp1_cache: Optional[Dict[str, Any]] = None,
    exp2_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    print("\n=== [Exp 4 / RQ4] Temporal Robustness Across Explicit / Implicit / Historical / Diachronic ===", flush=True)

    def _get_or_run(name: str, runner_fn) -> Dict[str, Any]:
        if exp1_cache and name in exp1_cache.get("systems", {}):
            return exp1_cache["systems"][name]
        if exp2_cache and name in exp2_cache.get("variants", {}):
            return exp2_cache["variants"][name]
        return runner_fn()

    models_eval: Dict[str, Dict[str, Any]] = {}
    for b_name in ("NaiveDenseRAG", "StandardCRAG", "RecencyWeightedRAG", "GraphRAGLite"):
        if b_name in baselines:
            models_eval[b_name] = _get_or_run(
                b_name,
                lambda b=baselines[b_name]: evaluate_system_on_qa(b, qa_dicts, doc_in_degrees, skip_llm=skip_llm, top_k=5),
            )

    # ChronoDebias w/o Intent Gate
    def _run_wo_intent():
        chronodebias.set_overrides(_full_chronodebias_overrides(enable_temporal_intent_gate=False))
        return evaluate_system_on_qa(chronodebias, qa_dicts, doc_in_degrees, skip_llm=skip_llm, top_k=5)

    models_eval["ChronoDebias_wo_IntentGate"] = _get_or_run("wo_Temporal_Intent_Gate", _run_wo_intent)

    # ChronoDebias w/o Implicit Conflict Detector
    def _run_wo_imp():
        chronodebias.set_overrides(_full_chronodebias_overrides(enable_implicit_conflict=False))
        return evaluate_system_on_qa(chronodebias, qa_dicts, doc_in_degrees, skip_llm=skip_llm, top_k=5)

    models_eval["ChronoDebias_wo_ImplicitDet"] = _get_or_run("wo_Implicit_Conflict", _run_wo_imp)

    # ChronoDebias Full
    def _run_full():
        chronodebias.set_overrides(_full_chronodebias_overrides())
        return evaluate_system_on_qa(chronodebias, qa_dicts, doc_in_degrees, skip_llm=skip_llm, top_k=5)

    models_eval["ChronoDebias"] = _get_or_run("ChronoDebias", _run_full)
    chronodebias.set_overrides(_full_chronodebias_overrides())

    subset_table: Dict[str, Dict[str, Any]] = {}
    for m_name, m_data in models_eval.items():
        s = m_data["summary"]
        row = {
            "explicit_latest_acc": s["explicit_latest_answer_acc"] if (not skip_llm and "explicit_latest_answer_acc" in s) else s["explicit_latest_retrieval_acc"],
            "implicit_latest_acc": s["implicit_latest_answer_acc"] if (not skip_llm and "implicit_latest_answer_acc" in s) else s["implicit_latest_retrieval_acc"],
            "historical_acc": s["historical_answer_acc"] if (not skip_llm and "historical_answer_acc" in s) else s["historical_retrieval_acc"],
            "diachronic_acc": s["diachronic_answer_acc"] if (not skip_llm and "diachronic_answer_acc" in s) else s["diachronic_retrieval_acc"],
            "explicit_latest_retrieval_acc": s["explicit_latest_retrieval_acc"],
            "implicit_latest_retrieval_acc": s["implicit_latest_retrieval_acc"],
            "historical_retrieval_acc": s["historical_retrieval_acc"],
            "diachronic_retrieval_acc": s["diachronic_retrieval_acc"],
            "implicit_conflict_precision": s["implicit_conflict_precision"],
            "implicit_conflict_recall": s["implicit_conflict_recall"],
            "implicit_conflict_f1": s["implicit_conflict_f1"],
            "overall_conflict_f1": s["overall_conflict_f1"],
        }
        subset_table[m_name] = row
        print(
            f"  [{m_name:<28}] ExpLatest={row['explicit_latest_acc']*100:5.1f}% | "
            f"ImpLatest={row['implicit_latest_acc']*100:5.1f}% | Hist={row['historical_acc']*100:5.1f}% | "
            f"Diachr={row['diachronic_acc']*100:5.1f}% | ImpConf-F1={row['implicit_conflict_f1']:.3f}",
            flush=True,
        )

    # Temporal Intent Classifier confusion accuracy on ChronoDebias
    cd_pq = models_eval["ChronoDebias"]["per_query"]
    intent_eval_items = [r for r in cd_pq if r.get("temporal_intent") in ("latest", "historical", "diachronic")]
    intent_correct = sum(1 for r in intent_eval_items if r.get("temporal_intent_pred") == r.get("temporal_intent"))
    intent_acc = round(intent_correct / max(1, len(intent_eval_items)), 4)

    # Significance of ChronoDebias vs RecencyWeightedRAG specifically on historical queries
    hist_sig = {}
    if "RecencyWeightedRAG" in models_eval:
        cd_hist = [r for r in cd_pq if r.get("category") == "temporal_historical"]
        rw_hist = [r for r in models_eval["RecencyWeightedRAG"]["per_query"] if r.get("category") == "temporal_historical"]
        hist_sig = compare_systems_significance(cd_hist, rw_hist, metrics=["temporal_retrieval_acc", "hit_at_1"])

    return {
        "experiment": "Exp4_Temporal_Robustness",
        "dataset": bundle.name,
        "n_queries": len(qa_dicts),
        "skip_llm": skip_llm,
        "temporal_subset_metrics": subset_table,
        "temporal_intent_classifier_acc": intent_acc,
        "temporal_intent_n_evaluated": len(intent_eval_items),
        "significance_chronodebias_vs_recency_on_historical": hist_sig,
    }


# ---------------------------------------------------------------------------
# Exp 5 (RQ5): 10%-50% Incremental Evolution Efficiency + Dynamic Routing Pareto
# ---------------------------------------------------------------------------

def _make_single_section_edit(doc: BenchmarkDocument, edit_tag: str) -> BenchmarkDocument:
    """Simulates a realistic PKM incremental edit: appends/updates 1 paragraph while preserving prior chunks."""
    new_doc = deepcopy(doc)
    new_doc.content = (
        doc.content.rstrip()
        + f"\n\n## 增量修订记录 ({edit_tag})\n"
        + f"在 {edit_tag} 巡检中更新了该模块局部监控采样周期与告警阈值参数，其余历史章节保持不变。\n"
    )
    return new_doc


def run_exp5_efficiency_pareto(
    bundle: BenchmarkBundle,
    qa_dicts: List[Dict[str, Any]],
    doc_in_degrees: Dict[str, int],
    cfg: Dict[str, Any],
    embedder: BaseEmbedder,
    reranker: BaseReranker,
    llm: LLMClient,
    chronodebias: ChronoDebiasWrapper,
    skip_llm: bool,
    exp1_cache: Optional[Dict[str, Any]] = None,
    standard_model: str = "qwen3:8b",
    mid_model: str = "qwen3:14b",
    flagship_model: str = "qwen3.8:27b",
) -> Dict[str, Any]:
    print("\n=== [Exp 5 / RQ5] Incremental Evolution Efficiency (10%-50%) & Dynamic Routing Pareto ===", flush=True)
    edit_fractions = [0.10, 0.20, 0.30, 0.40, 0.50]

    # Use markdown/text docs for clean programmatic edit simulation (deterministic order)
    editable_docs = [d for d in bundle.documents if d.content and len(d.content) >= 120]
    if len(editable_docs) < 5:
        editable_docs = [d for d in bundle.documents if d.content] or list(bundle.documents)
    rng = random.Random(42)
    shuffled_docs = list(editable_docs)
    rng.shuffle(shuffled_docs)

    incremental_curve: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        tmp_root = Path(td)
        # Initialize clean in-memory indexed clones of ChronoDebias, NaiveDenseRAG, GraphRAGLite
        cd_eff = ChronoDebiasWrapper(
            cfg=cfg,
            embedder=embedder,
            reranker=reranker,
            llm=llm,
            storage_dir=tmp_root / "cd_eff_store",
            corpus_dir=None,  # In-memory bundle indexing for exact apples-to-apples programmatic edits
            name="ChronoDebias_IncSync",
        )
        nd_eff = NaiveDenseRAG(embedder=embedder, llm=None)
        gr_eff = GraphRAGLiteBaseline(embedder=embedder, llm=None)

        cd_full = cd_eff.index(bundle.documents, bundle.graph_edges)
        nd_full = nd_eff.index(bundle.documents, bundle.graph_edges)
        gr_full = gr_eff.index(bundle.documents, bundle.graph_edges)

        print(
            f"  [Full Index] ChronoDebias={cd_full.elapsed_ms:.1f}ms (emb={cd_full.embed_calls}, llm=0) | "
            f"NaiveDense={nd_full.elapsed_ms:.1f}ms (emb={nd_full.embed_calls}, llm=0) | "
            f"GraphRAGLite={gr_full.elapsed_ms:.1f}ms (emb={gr_full.embed_calls}, llm={gr_full.llm_calls}, tok={gr_full.estimated_tokens})",
            flush=True,
        )

        for frac in edit_fractions:
            n_mod = max(1, int(round(len(shuffled_docs) * frac)))
            tag = f"evo_{int(frac * 100)}pct"
            mod_docs = [_make_single_section_edit(d, tag) for d in shuffled_docs[:n_mod]]

            # Bypass disk/RAM embedding caches during timed incremental_update so Exp 5 measures REAL embedder latency!
            def _set_uncached(flag: bool) -> None:
                if isinstance(embedder, DiskCachedEmbedder):
                    embedder.bypass_cache = flag
                    if flag and hasattr(embedder.inner, "_cache"):
                        embedder.inner._cache.clear()
                elif hasattr(embedder, "_cache") and flag:
                    embedder._cache.clear()

            _set_uncached(True)
            cd_upd = cd_eff.incremental_update(mod_docs)
            _set_uncached(True)
            nd_upd = nd_eff.incremental_update(mod_docs)
            _set_uncached(True)
            gr_upd = gr_eff.incremental_update(mod_docs)
            _set_uncached(False)

            cd_reuse_pct = round(100.0 * cd_upd.reused_chunks / max(1, cd_upd.reused_chunks + cd_upd.recomputed_chunks), 2)
            print(
                f"  [Edit {int(frac*100):2d}% ({n_mod:3d} docs)] "
                f"ChronoDebias={cd_upd.elapsed_ms:6.1f}ms (emb={cd_upd.embed_calls:4d}, reuse={cd_reuse_pct:5.1f}%, llm=0) | "
                f"NaiveDense={nd_upd.elapsed_ms:6.1f}ms (emb={nd_upd.embed_calls:4d}) | "
                f"GraphRAGLite={gr_upd.elapsed_ms:6.1f}ms (emb={gr_upd.embed_calls:4d}, llm={gr_upd.llm_calls:4d}, tok={gr_upd.estimated_tokens})",
                flush=True,
            )

            incremental_curve.append({
                "edit_fraction": frac,
                "edit_pct": int(frac * 100),
                "num_modified_docs": n_mod,
                "chronodebias": cd_upd.to_dict(),
                "chronodebias_chunk_reuse_pct": cd_reuse_pct,
                "naive_dense": nd_upd.to_dict(),
                "graphrag_lite": gr_upd.to_dict(),
            })

            # Restore original docs using cached embeddings (untimed) so each edit fraction starts from clean base state
            orig_docs = shuffled_docs[:n_mod]
            cd_eff.incremental_update(orig_docs)
            nd_eff.incremental_update(orig_docs)
            gr_eff.incremental_update(orig_docs)

        cd_eff.close()

    # Part B: Conflict-Triggered Dynamic LLM Routing Analysis (+ Live E2E Pareto when skip_llm=False)
    if exp1_cache and "ChronoDebias" in exp1_cache.get("systems", {}):
        cd_pq = exp1_cache["systems"]["ChronoDebias"]["per_query"]
    else:
        chronodebias.set_overrides(_full_chronodebias_overrides())
        cd_pq = evaluate_system_on_qa(chronodebias, qa_dicts, doc_in_degrees, skip_llm=True, top_k=5)["per_query"]

    state_counts = Counter(str(r.get("crag_state") or "UNKNOWN") for r in cd_pq)
    tier_counts = Counter(str(r.get("recommended_llm_tier") or "standard") for r in cd_pq)
    by_cat_states: Dict[str, Dict[str, int]] = {}
    for r in cd_pq:
        cat = str(r.get("category", "unknown"))
        st = str(r.get("crag_state") or "HIGH_CONF_DIRECT")
        by_cat_states.setdefault(cat, {})
        by_cat_states[cat][st] = by_cat_states[cat].get(st, 0) + 1

    flagship_ratio = round(tier_counts.get("flagship", 0) / max(1, len(cd_pq)), 4)
    routing_profile = {
        "n_queries": len(cd_pq),
        "crag_state_distribution": dict(state_counts),
        "llm_tier_distribution": dict(tier_counts),
        "flagship_escalation_rate": flagship_ratio,
        "by_category_crag_states": by_cat_states,
        "pareto_mode": "routing_profile_only" if skip_llm else "live_e2e_gpu",
        "pareto_points": [],
    }

    # In full E2E mode, measure real Pareto points across Always-8B, Always-14B, Always-27B, and Dynamic Routing
    if not skip_llm:
        ollama_url = cfg["models"].get("ollama_base_url", "http://127.0.0.1:11434")
        pareto_subset = stratified_sample_items(qa_dicts, n_samples=min(60, len(qa_dicts)), seed=42)
        model_tier_cache: Dict[str, Dict[str, Dict[str, Any]]] = {}

        for tag_label, m_tag in [("standard_8b", standard_model), ("mid_14b", mid_model), ("flagship_27b", flagship_model)]:
            try:
                llm.model = m_tag
                # Probe model availability
                _ = llm.chat("Helper.", "Reply OK", max_tokens=6, temperature=0.0)
                chronodebias.set_overrides(_full_chronodebias_overrides())
                res = evaluate_system_on_qa(
                    chronodebias, pareto_subset, doc_in_degrees, skip_llm=False, top_k=5
                )
                model_tier_cache[tag_label] = {str(r["id"]): r for r in res["per_query"]}
                s = res["summary"]
                routing_profile["pareto_points"].append({
                    "strategy": f"Always-{m_tag}",
                    "model_tag": m_tag,
                    "flagship_ratio": 1.0 if tag_label == "flagship_27b" else 0.0,
                    "avg_latency_ms": s["avg_latency_ms"],
                    "p50_latency_ms": s["p50_latency_ms"],
                    "answer_kw_recall": s.get("answer_kw_recall", 0.0),
                    "latest_version_answer_acc": s.get("latest_version_answer_acc", 0.0),
                    "abstention_f1": s["abstention_f1"],
                })
                unload_ollama_model(ollama_url, m_tag)
            except Exception as exc:
                print(f"  [PARETO_SKIP] Model `{m_tag}` unavailable ({exc}).", flush=True)

        # Compose genuine conflict-triggered dynamic routing points from the measured per-query outputs!
        if "flagship_27b" in model_tier_cache:
            for base_key, base_name in [("standard_8b", standard_model), ("mid_14b", mid_model)]:
                if base_key not in model_tier_cache:
                    continue
                routed_recs: List[Dict[str, Any]] = []
                n_esc = 0
                for item in pareto_subset:
                    qid = str(item["id"])
                    base_rec = model_tier_cache[base_key][qid]
                    if base_rec.get("recommended_llm_tier") == "flagship":
                        routed_recs.append(model_tier_cache["flagship_27b"][qid])
                        n_esc += 1
                    else:
                        routed_recs.append(base_rec)
                rs = aggregate_metrics(routed_recs, eval_e2e=True)
                routing_profile["pareto_points"].append({
                    "strategy": f"Dynamic({base_name}->{flagship_model})",
                    "model_tag": f"{base_name}+{flagship_model}",
                    "flagship_ratio": round(n_esc / max(1, len(routed_recs)), 4),
                    "avg_latency_ms": rs["avg_latency_ms"],
                    "p50_latency_ms": rs["p50_latency_ms"],
                    "answer_kw_recall": rs.get("answer_kw_recall", 0.0),
                    "latest_version_answer_acc": rs.get("latest_version_answer_acc", 0.0),
                    "abstention_f1": rs["abstention_f1"],
                })

    return {
        "experiment": "Exp5_Evolution_Efficiency_And_Pareto",
        "dataset": bundle.name,
        "full_index_baselines": {
            "chronodebias": cd_full.to_dict(),
            "naive_dense": nd_full.to_dict(),
            "graphrag_lite": gr_full.to_dict(),
        },
        "incremental_evolution_curve": incremental_curve,
        "dynamic_routing_and_pareto": routing_profile,
    }


# ---------------------------------------------------------------------------
# Exp 6 (RQ6): Automated Failure Taxonomy & Curated Case Studies
# ---------------------------------------------------------------------------

FAILURE_CATEGORIES: Tuple[str, ...] = (
    "Multi-Hop Broken Link",
    "Hub Pollution",
    "Implicit Conflict Miss",
    "Temporal Intent Misclassification",
    "OCR/VLM Noise",
    "Abstention Boundary Error",
    "Distractor Confusion",
)


def _classify_failure_reasons(
    qa_item: Dict[str, Any],
    rec: Dict[str, Any],
    hub_titles: set,
) -> List[str]:
    """Deterministically categorizes error root causes for any failed query record."""
    reasons: List[str] = []
    cat = str(qa_item.get("category", ""))
    expect_refusal = bool(qa_item.get("expect_refusal", False))

    # 1. Abstention Boundary Error (missed OOD refusal or false refusal on answerable query)
    if expect_refusal and not rec.get("refused", False):
        return ["Abstention Boundary Error"]
    if (not expect_refusal) and rec.get("refused", False):
        return ["Abstention Boundary Error"]
    if expect_refusal:
        return []

    # Check if query had any failure (missed Hit@1, missed Multi-Hop full recall, missed temporal ordering, or missed implicit conflict)
    missed_hit1 = float(rec.get("hit_at_1", 1.0)) < 0.5
    missed_mh = (cat == "multi_hop") and (float(rec.get("multihop_full_recall_at_5", 1.0)) < 0.5)
    missed_temp = (cat.startswith("temporal_")) and (float(rec.get("temporal_retrieval_acc", 1.0)) < 0.5)
    missed_imp_conf = (cat == "temporal_implicit") and (not rec.get("conflict_detected", False))

    if not (missed_hit1 or missed_mh or missed_temp or missed_imp_conf):
        return []

    # 2. Implicit Conflict Miss
    if missed_imp_conf:
        reasons.append("Implicit Conflict Miss")

    # 3. Temporal Intent Misclassification
    gt_intent = str(qa_item.get("temporal_intent", "none"))
    pred_intent = rec.get("temporal_intent_pred")
    if missed_temp and gt_intent in ("latest", "historical", "diachronic") and pred_intent and pred_intent != gt_intent:
        reasons.append("Temporal Intent Misclassification")

    # 4. Hub Pollution: non-target hub doc appeared ahead of first expected doc (or in top-K when Hit@1 missed)
    retrieved_titles = list(rec.get("retrieved_doc_titles", []))
    exp_set = set(qa_item.get("expected_docs", []))
    first_rank = rec.get("first_hit_rank") or (len(retrieved_titles) + 1)
    top_before_hit = retrieved_titles[: max(1, first_rank - 1)]
    if any((t in hub_titles and t not in exp_set) for t in top_before_hit):
        reasons.append("Hub Pollution")

    # 5. OCR/VLM Noise
    if cat == "multimodal" and missed_hit1:
        reasons.append("OCR/VLM Noise")

    # 6. Multi-Hop Broken Link
    if missed_mh:
        reasons.append("Multi-Hop Broken Link")

    # 7. Fallback Distractor Confusion if still failed without specific structural root cause
    if not reasons:
        reasons.append("Distractor Confusion")

    return reasons


def run_exp6_error_taxonomy_and_cases(
    bundle: BenchmarkBundle,
    qa_dicts: List[Dict[str, Any]],
    exp1_results: Dict[str, Any],
) -> Dict[str, Any]:
    print("\n=== [Exp 6 / RQ6] Automated Failure Taxonomy & Case Study Extraction ===", flush=True)
    qa_by_id = {str(q["id"]): q for q in qa_dicts}
    hub_titles = bundle.hub_doc_titles(threshold=10)

    taxonomy_by_system: Dict[str, Dict[str, Any]] = {}
    for sys_name in ("NaiveDenseRAG", "RecencyWeightedRAG", "GraphRAGLite", "ChronoDebias"):
        if sys_name not in exp1_results.get("systems", {}):
            continue
        counts = {fc: 0 for fc in FAILURE_CATEGORIES}
        failed_query_count = 0
        examples_by_cat: Dict[str, List[str]] = defaultdict(list)

        for rec in exp1_results["systems"][sys_name]["per_query"]:
            qid = str(rec["id"])
            item = qa_by_id[qid]
            rs = _classify_failure_reasons(item, rec, hub_titles)
            if rs:
                failed_query_count += 1
                for r_name in rs:
                    counts[r_name] += 1
                    if len(examples_by_cat[r_name]) < 3:
                        examples_by_cat[r_name].append(qid)

        total_tags = sum(counts.values())
        taxonomy_by_system[sys_name] = {
            "total_queries": len(exp1_results["systems"][sys_name]["per_query"]),
            "failed_queries": failed_query_count,
            "total_error_tags": total_tags,
            "counts": counts,
            "percentages": {
                k: round(100.0 * v / max(1, total_tags), 2) for k, v in counts.items()
            },
            "sample_error_ids": dict(examples_by_cat),
        }
        print(f"  [{sys_name:<18}] failed_queries={failed_query_count} | {counts}", flush=True)

    # Extract curated real Case Studies with full trace, citations & conflict cards
    raw_outs = exp1_results.get("raw_system_outputs", {})
    cd_pq_map = {str(r["id"]): r for r in exp1_results["systems"]["ChronoDebias"]["per_query"]}
    gr_pq_map = {str(r["id"]): r for r in exp1_results["systems"].get("GraphRAGLite", {}).get("per_query", [])}
    rw_pq_map = {str(r["id"]): r for r in exp1_results["systems"].get("RecencyWeightedRAG", {}).get("per_query", [])}
    nd_pq_map = {str(r["id"]): r for r in exp1_results["systems"].get("NaiveDenseRAG", {}).get("per_query", [])}

    case_studies: List[Dict[str, Any]] = []

    def _pack_case(case_type: str, qid: str, compare_sys: str) -> Dict[str, Any]:
        item = qa_by_id[qid]
        cd_out = raw_outs.get("ChronoDebias", {}).get(qid, {})
        cmp_out = raw_outs.get(compare_sys, {}).get(qid, {})
        return {
            "case_type": case_type,
            "qa_id": qid,
            "category": item.get("category"),
            "query": item.get("query"),
            "temporal_intent_gt": item.get("temporal_intent"),
            "expected_docs": item.get("expected_docs"),
            "deprecated_docs": item.get("deprecated_docs"),
            "chronodebias_metrics": cd_pq_map.get(qid),
            "chronodebias_output": {
                "top5_docs": [
                    {
                        "doc_title": c.get("doc_title"),
                        "chunk_id": c.get("chunk_id"),
                        "created_at": c.get("created_at"),
                        "version_status": c.get("version_status"),
                        "in_degree": c.get("in_degree"),
                        "score": c.get("score"),
                        "channels": c.get("recall_channels"),
                    }
                    for c in cd_out.get("retrieved_chunks", [])[:5]
                ],
                "conflicts": cd_out.get("conflicts", []),
                "crag_state": cd_out.get("crag_state"),
                "temporal_intent_pred": cd_out.get("temporal_intent_pred"),
                "recommended_llm_tier": cd_out.get("recommended_llm_tier"),
                "refused": cd_out.get("refused"),
                "answer_preview": str(cd_out.get("answer", ""))[:400],
            },
            "comparison_system": compare_sys,
            "comparison_top5_docs": [
                {
                    "doc_title": c.get("doc_title"),
                    "created_at": c.get("created_at"),
                    "in_degree": c.get("in_degree"),
                    "score": c.get("score"),
                }
                for c in cmp_out.get("retrieved_chunks", [])[:5]
            ],
        }

    # Case 1: Hub-Bias Rescue (ChronoDebias Hit@1=1 while GraphRAGLite suffered hub pollution)
    for q in qa_dicts:
        qid = str(q["id"])
        if qid in cd_pq_map and qid in gr_pq_map:
            if cd_pq_map[qid].get("hit_at_1") == 1.0 and gr_pq_map[qid].get("hit_at_1") == 0.0 and gr_pq_map[qid].get("hub_fp_ratio", 0) > 0:
                case_studies.append(_pack_case("hub_bias_rescue", qid, "GraphRAGLite"))
                break

    # Case 2: Zero-Metadata Implicit Conflict Detection
    for q in qa_dicts:
        qid = str(q["id"])
        if q.get("category") == "temporal_implicit" and qid in cd_pq_map:
            if cd_pq_map[qid].get("conflict_detected") and cd_pq_map[qid].get("temporal_retrieval_acc") == 1.0:
                case_studies.append(_pack_case("zero_metadata_implicit_conflict", qid, "NaiveDenseRAG"))
                break

    # Case 3: Historical Query Protection (ChronoDebias succeeds while RecencyWeightedRAG fails)
    for q in qa_dicts:
        qid = str(q["id"])
        if q.get("category") == "temporal_historical" and qid in cd_pq_map and qid in rw_pq_map:
            if cd_pq_map[qid].get("temporal_retrieval_acc") == 1.0 and rw_pq_map[qid].get("temporal_retrieval_acc") == 0.0:
                case_studies.append(_pack_case("historical_query_protection", qid, "RecencyWeightedRAG"))
                break

    # Case 4: Near-OOD Hard Abstention
    for q in qa_dicts:
        qid = str(q["id"])
        if q.get("expect_refusal") and qid in cd_pq_map and cd_pq_map[qid].get("refused"):
            case_studies.append(_pack_case("near_ood_abstention", qid, "NaiveDenseRAG"))
            break

    # Case 5: Honest ChronoDebias Failure Case
    for q in qa_dicts:
        qid = str(q["id"])
        if not q.get("expect_refusal") and qid in cd_pq_map:
            rs = _classify_failure_reasons(q, cd_pq_map[qid], hub_titles)
            if rs:
                cs = _pack_case("chronodebias_failure_analysis", qid, "NaiveDenseRAG")
                cs["failure_reasons"] = rs
                case_studies.append(cs)
                break

    return {
        "experiment": "Exp6_Error_Taxonomy_And_Case_Studies",
        "dataset": bundle.name,
        "taxonomy_by_system": taxonomy_by_system,
        "case_studies": case_studies,
    }


# ---------------------------------------------------------------------------
# Publication-Ready LaTeX Table Exporters
# ---------------------------------------------------------------------------

def _esc_tex(s: str) -> str:
    return (
        str(s)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def export_latex_tables(results_bundle: Dict[str, Any], tables_dir: Path) -> List[str]:
    tables_dir.mkdir(parents=True, exist_ok=True)
    written: List[str] = []

    # Table 1: Main Comparison (Exp 1)
    if "exp1" in results_bundle:
        e1 = results_bundle["exp1"]
        systems = e1["systems"]
        sigs = e1["significance_chronodebias_vs_baselines"]
        order = [k for k in ("NaiveDenseRAG", "BM25PlusReranker", "StandardCRAG", "RecencyWeightedRAG", "GraphRAGLite", "ChronoDebias") if k in systems]
        skip_llm = e1["skip_llm"]

        lines = [
            "% Auto-generated by scripts/run_paper_experiments.py (Exp 1)",
            "\\begin{table*}[t]",
            "\\centering",
            f"\\caption{{Main Performance Comparison on {_esc_tex(e1['dataset'])} ($N={e1['n_queries']}$ queries; mode: {'Retrieval-Only' if skip_llm else 'End-to-End'}). "
            "Superscripts $^*$ ($p<0.05$) and $^{**}$ ($p<0.01$) denote statistically significant improvements of ChronoDebias over the respective baseline via both paired $t$-test and Wilcoxon signed-rank test.}",
            "\\label{tab:exp1_main}",
            "\\small",
            "\\begin{tabular}{lccccccc}",
            "\\toprule",
            "\\textbf{Method} & \\textbf{Hit@1 (\\%)} & \\textbf{Hit@5 (\\%)} & \\textbf{MRR@5} & \\textbf{MH-Full@5 (\\%)} & \\textbf{Hub-FPR $\\downarrow$ (\\%)} & \\textbf{Imp. Conf. F1} & \\textbf{Abst. F1} \\\\",
            "\\midrule",
        ]
        for s_name in order:
            sm = systems[s_name]["summary"]
            is_cd = s_name == "ChronoDebias"
            def _sig_if_better(metric_key: str, higher_is_better: bool = True) -> str:
                if is_cd:
                    return ""
                entry = sigs.get(s_name, {}).get(metric_key, {})
                delta = float(entry.get("delta", 0.0))
                improved = (delta > 0.0) if higher_is_better else (delta < 0.0)
                return str(entry.get("sig_both", "")) if improved else ""

            sig_h1 = _sig_if_better("hit_at_1", higher_is_better=True)
            sig_mrr = _sig_if_better("mrr_at_5", higher_is_better=True)
            sig_hub = _sig_if_better("hub_fp_ratio", higher_is_better=False)

            def _cell(val: str, sig: str = "") -> str:
                sup = f"$^{{{sig}}}$" if sig else ""
                return f"\\textbf{{{val}}}" if is_cd else f"{val}{sup}"

            disp = "\\textbf{ChronoDebias (Ours)}" if is_cd else _esc_tex(s_name)
            v_h1 = f"{sm['hit_at_1']*100:.1f}"
            v_h5 = f"{sm['hit_at_5']*100:.1f}"
            v_mrr = f"{sm['mrr_at_5']:.3f}"
            v_mh = f"{sm['multihop_full_recall_at_5']*100:.1f}"
            v_hub = f"{sm['hub_fp_ratio']*100:.1f}"
            v_imp = f"{sm['implicit_conflict_f1']:.3f}"
            v_abs = f"{sm['abstention_f1']:.3f}"
            lines.append(
                f"{disp} & {_cell(v_h1, sig_h1)} & {_cell(v_h5)} & {_cell(v_mrr, sig_mrr)} & "
                f"{_cell(v_mh)} & {_cell(v_hub, sig_hub)} & {_cell(v_imp)} & {_cell(v_abs)} \\\\"
            )
        lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
        p = tables_dir / "table_exp1_main.tex"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(str(p))

    # Table 2: Single-Variable Ablation (Exp 2)
    if "exp2" in results_bundle:
        e2 = results_bundle["exp2"]
        lines = [
            "% Auto-generated by scripts/run_paper_experiments.py (Exp 2)",
            "\\begin{table*}[t]",
            "\\centering",
            f"\\caption{{Single-Variable Ablation Study on {_esc_tex(e2['dataset'])} ($N={e2['n_queries']}$, cache disabled to prevent timing contamination).}}",
            "\\label{tab:exp2_ablation}",
            "\\small",
            "\\begin{tabular}{lccccccc}",
            "\\toprule",
            "\\textbf{Variant} & \\textbf{Hit@1 (\\%)} & \\textbf{Hit@5 (\\%)} & \\textbf{MRR@5} & \\textbf{Hub-FPR $\\downarrow$ (\\%)} & \\textbf{Hist. Acc. (\\%)} & \\textbf{Imp. Conf. F1} & \\textbf{Abst. F1} \\\\",
            "\\midrule",
        ]
        for v_id in e2["variant_order"]:
            vd = e2["variants"][v_id]
            sm = vd["summary"]
            lbl = vd["label"]
            if v_id == "Full_ChronoDebias":
                lbl = f"\\textbf{{{lbl}}}"
            lines.append(
                f"{lbl} & {sm['hit_at_1']*100:.1f} & {sm['hit_at_5']*100:.1f} & {sm['mrr_at_5']:.3f} & "
                f"{sm['hub_fp_ratio']*100:.1f} & {sm['historical_retrieval_acc']*100:.1f} & "
                f"{sm['implicit_conflict_f1']:.3f} & {sm['abstention_f1']:.3f} \\\\"
            )
        lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
        p = tables_dir / "table_exp2_ablation.tex"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(str(p))

    # Table 3: Degree-Bucketed Hub-Bias (Exp 3)
    if "exp3" in results_bundle:
        e3 = results_bundle["exp3"]
        lines = [
            "% Auto-generated by scripts/run_paper_experiments.py (Exp 3)",
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Degree-Bucketed Hit@1 (\\%) and Hub False-Positive Ratio (Hub-FPR@5 $\\downarrow$) Across Target Backlink In-Degree Buckets.}",
            "\\label{tab:exp3_hub_bias}",
            "\\small",
            "\\begin{tabular}{lccccc}",
            "\\toprule",
            "\\textbf{Method} & \\textbf{Deg 1--2} & \\textbf{Deg 3--5} & \\textbf{Deg 6--10} & \\textbf{Deg $>$10} & \\textbf{Hub-FPR $\\downarrow$} \\\\",
            "\\midrule",
        ]
        for m_key, m_val in e3["degree_bucket_comparison"].items():
            db = m_val["degree_buckets"]
            lines.append(
                f"{_esc_tex(m_key)} & {db['1-2']['hit_at_1']*100:.1f} & {db['3-5']['hit_at_1']*100:.1f} & "
                f"{db['6-10']['hit_at_1']*100:.1f} & {db['>10']['hit_at_1']*100:.1f} & {m_val['overall_hub_fp_ratio']*100:.1f} \\\\"
            )
        lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
        p = tables_dir / "table_exp3_hub_bias.tex"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(str(p))

    # Table 4: Temporal 4-Subset Breakdown (Exp 4)
    if "exp4" in results_bundle:
        e4 = results_bundle["exp4"]
        lines = [
            "% Auto-generated by scripts/run_paper_experiments.py (Exp 4)",
            "\\begin{table*}[t]",
            "\\centering",
            "\\caption{Temporal Robustness Breakdown Across Explicit Deprecated, Zero-Metadata Implicit, Historical, and Diachronic Subsets (\\%).}",
            "\\label{tab:exp4_temporal}",
            "\\small",
            "\\begin{tabular}{lccccc}",
            "\\toprule",
            "\\textbf{Method} & \\textbf{Explicit Latest} & \\textbf{Implicit Latest} & \\textbf{Historical} & \\textbf{Diachronic} & \\textbf{Implicit Conf. F1} \\\\",
            "\\midrule",
        ]
        for m_name, row in e4["temporal_subset_metrics"].items():
            disp = "\\textbf{ChronoDebias (Full)}" if m_name == "ChronoDebias" else _esc_tex(m_name)
            lines.append(
                f"{disp} & {row['explicit_latest_acc']*100:.1f} & {row['implicit_latest_acc']*100:.1f} & "
                f"{row['historical_acc']*100:.1f} & {row['diachronic_acc']*100:.1f} & {row['implicit_conflict_f1']:.3f} \\\\"
            )
        lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
        p = tables_dir / "table_exp4_temporal.tex"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(str(p))

    # Table 5: Evolution Efficiency (Exp 5)
    if "exp5" in results_bundle:
        e5 = results_bundle["exp5"]
        lines = [
            "% Auto-generated by scripts/run_paper_experiments.py (Exp 5)",
            "\\begin{table*}[t]",
            "\\centering",
            "\\caption{Incremental Corpus Evolution Cost (10\\%--50\\% Document Edits): Two-Level SHA-256 Sync (ChronoDebias) vs. Doc-Level Dense vs. LightRAG/GraphRAG.}",
            "\\label{tab:exp5_efficiency}",
            "\\small",
            "\\begin{tabular}{c|ccc|cc|ccc}",
            "\\toprule",
            "\\textbf{Edit \\%} & \\multicolumn{3}{c|}{\\textbf{ChronoDebias (SHA-256)}} & \\multicolumn{2}{c|}{\\textbf{NaiveDense (Doc)}} & \\multicolumn{3}{c}{\\textbf{GraphRAGLite (LightRAG)}} \\\\",
            " & Time (ms) & Emb Calls & Reuse (\\%) & Time (ms) & Emb Calls & Time (ms) & LLM Calls & Est. Tokens \\\\",
            "\\midrule",
        ]
        for pt in e5["incremental_evolution_curve"]:
            cd = pt["chronodebias"]
            nd = pt["naive_dense"]
            gr = pt["graphrag_lite"]
            lines.append(
                f"{pt['edit_pct']}\\% & {cd['elapsed_ms']:.1f} & {cd['embed_calls']} & {pt['chronodebias_chunk_reuse_pct']:.1f}\\% & "
                f"{nd['elapsed_ms']:.1f} & {nd['embed_calls']} & {gr['elapsed_ms']:.1f} & {gr['llm_calls']} & {gr['estimated_tokens']:,} \\\\"
            )
        lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
        p = tables_dir / "table_exp5_efficiency.tex"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(str(p))

    # Table 6: Error Taxonomy (Exp 6)
    if "exp6" in results_bundle:
        e6 = results_bundle["exp6"]
        tax = e6["taxonomy_by_system"]
        sys_list = [s for s in ("NaiveDenseRAG", "RecencyWeightedRAG", "GraphRAGLite", "ChronoDebias") if s in tax]
        cols = "l" + "c" * len(sys_list)
        hdr = " & ".join(f"\\textbf{{{_esc_tex(s)}}}" for s in sys_list)
        lines = [
            "% Auto-generated by scripts/run_paper_experiments.py (Exp 6)",
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Automated Failure Taxonomy Error Counts Across Systems (Exp 6).}",
            "\\label{tab:exp6_error_taxonomy}",
            "\\small",
            f"\\begin{{tabular}}{{{cols}}}",
            "\\toprule",
            f"\\textbf{{Failure Category}} & {hdr} \\\\",
            "\\midrule",
        ]
        for fc in FAILURE_CATEGORIES:
            vals = " & ".join(str(tax[s]["counts"].get(fc, 0)) for s in sys_list)
            lines.append(f"{_esc_tex(fc)} & {vals} \\\\")
        tot_vals = " & ".join(str(tax[s]["failed_queries"]) for s in sys_list)
        lines.extend([
            "\\midrule",
            f"\\textbf{{Total Failed Queries}} & {tot_vals} \\\\",
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ])
        p = tables_dir / "table_exp6_error_taxonomy.tex"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(str(p))

    return written


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="ChronoDebias Unified Paper Experiment Runner (Exp 1-6)")
    parser.add_argument("--exp", type=str, default="1,2,3,4,5,6", help="Comma-separated experiments to run (1..6)")
    parser.add_argument("--dataset", type=str, default="pkm_evobench", choices=["pkm_evobench", "multihop_rag", "timeqa"])
    parser.add_argument("--dataset-dir", type=str, default=None, help="Optional override path for dataset root/cache")
    parser.add_argument("--mode", type=str, default="retrieval_only", choices=["retrieval_only", "e2e", "smoke"])
    parser.add_argument("--embedder", type=str, default="ollama", choices=["ollama", "hf", "hash_smoke", "openai_compat"])
    parser.add_argument("--reranker", type=str, default="onnx", choices=["onnx", "lexical"])
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "eval" / "paper_results")
    parser.add_argument("--max-queries", type=int, default=None, help="Optional stratified cap (defaults to 48 in --mode smoke)")
    parser.add_argument("--max-docs", type=int, default=None, help="Optional max corpus docs cap for large public datasets (retains all gold evidence docs)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse-index", action="store_true", help="Reuse existing ChronoDebias index in output-dir/_index_cache if present")
    parser.add_argument("--no-memoize", action="store_true", help="Disable deterministic embedding/reranker score memoization during retrieval_only sweeps")
    parser.add_argument("--use-llm-vision", action="store_true", help="Enable offline VLM parsing during PKM-EvoBench indexing")
    parser.add_argument("--allow-smoke-judge", action="store_true", help="Allow deterministic offline judge rubric in E2E smoke mode")
    parser.add_argument("--standard-model", type=str, default="qwen3:8b")
    parser.add_argument("--mid-model", type=str, default="qwen3:14b")
    parser.add_argument("--flagship-model", type=str, default="qwen3.8:27b")
    args = parser.parse_args()

    exp_nums = sorted({int(x.strip()) for x in args.exp.split(",") if x.strip()})
    skip_llm = args.mode in ("retrieval_only", "smoke")
    max_q = args.max_queries if args.max_queries is not None else (48 if args.mode == "smoke" else None)

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = out_dir / "tables"

    cfg = load_config()
    if args.standard_model:
        cfg["models"]["llm_model"] = args.standard_model

    # Ensure local Ollama never traverses a system HTTP proxy
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    os.environ["no_proxy"] = "127.0.0.1,localhost"

    hw = detect_hardware()
    print(f"=== [ChronoDebias Paper Experiments] ===", flush=True)
    print(f"  Dataset={args.dataset} | Exps={exp_nums} | Mode={args.mode} | Embedder={args.embedder} | Reranker={args.reranker}", flush=True)
    print(f"  Hardware={hw['accelerator']} ({hw['vram']}) | OutputDir={out_dir}", flush=True)

    # 1. Load Benchmark Bundle (resolve default dirs relative to PROJECT_ROOT so CWD never breaks)
    load_kwargs: Dict[str, Any] = {}
    if args.dataset_dir:
        load_kwargs["root_or_cache_dir"] = args.dataset_dir
    else:
        default_dirs = {
            "pkm_evobench": PROJECT_ROOT / "data" / "pkm_evobench",
            "multihop_rag": PROJECT_ROOT / "data" / "public_benchmarks" / "multihop_rag",
            "timeqa": PROJECT_ROOT / "data" / "public_benchmarks" / "timeqa",
        }
        if args.dataset in default_dirs:
            load_kwargs["root_or_cache_dir"] = default_dirs[args.dataset]
    if args.dataset == "multihop_rag":
        if args.max_docs is not None:
            load_kwargs["max_docs"] = args.max_docs
        if max_q is not None:
            load_kwargs["max_queries"] = max_q
    elif args.dataset == "timeqa" and max_q is not None:
        # Load slightly more raw TimeQA records if needed so stratification covers latest/historical/diachronic cleanly
        load_kwargs["max_queries"] = max_q * 2
    bundle = load_benchmark(args.dataset, **load_kwargs)
    all_qa_dicts = [q.to_dict() for q in bundle.qa_items]
    if max_q is not None and max_q < len(all_qa_dicts):
        qa_dicts = stratified_sample_items(all_qa_dicts, n_samples=max_q, seed=args.seed)
    else:
        qa_dicts = all_qa_dicts

    doc_in_degrees = bundle.in_degree_by_title()
    doc_in_degrees.update(bundle.in_degree_by_doc_id())
    print(
        f"  Loaded `{bundle.name}`: {len(bundle.documents)} docs, {len(bundle.graph_edges)} edges, "
        f"{len(qa_dicts)}/{len(all_qa_dicts)} QA items evaluated.",
        flush=True,
    )

    # 2. Initialize Embedder, Reranker, LLM, and Optional Heterogeneous Judge
    memo_dir = out_dir / "_embed_cache"
    enable_memo = (not args.no_memoize) and (args.mode in ("retrieval_only", "smoke"))
    embedder, embedder_label = build_embedder(
        args.embedder, cfg, cache_dir=memo_dir, use_disk_cache=enable_memo
    )
    reranker, reranker_label = build_reranker(
        args.reranker, cfg, cache_dir=memo_dir, memoize=enable_memo
    )
    llm: LLMClient = OfflineDeterministicLLMClient(cfg) if skip_llm else LLMClient(cfg)

    judge: Optional[HeterogeneousJudge] = None
    if not skip_llm:
        try:
            judge = HeterogeneousJudge.from_env(
                generator_model=llm.model,
                allow_smoke_fallback=args.allow_smoke_judge,
            )
            print(f"  Heterogeneous Judge: {judge.metadata()}", flush=True)
        except Exception as exc:
            print(f"  [WARN] Judge disabled ({exc}); E2E will still compute deterministic + ALCE metrics.", flush=True)

    # 3. Build & Index Systems once in isolated storage
    storage_root = out_dir / "_index_cache" / f"{args.dataset}_{args.embedder}"
    reuse_ready = args.reuse_index and (storage_root / "chronodebias" / "metadata.db").exists()
    if not reuse_ready and storage_root.exists():
        shutil.rmtree(storage_root, ignore_errors=True)
    storage_root.mkdir(parents=True, exist_ok=True)

    chronodebias = ChronoDebiasWrapper(
        cfg=cfg,
        embedder=embedder,
        reranker=reranker,
        llm=llm,
        storage_dir=storage_root / "chronodebias",
        corpus_dir=bundle.corpus_dir if args.dataset == "pkm_evobench" else None,
        use_llm_vision=args.use_llm_vision,
    )

    baselines: Dict[str, BaseRAGSystem] = {}
    need_baselines = any(e in exp_nums for e in (1, 3, 4, 6))
    if need_baselines:
        baselines = {
            "NaiveDenseRAG": NaiveDenseRAG(embedder=embedder, llm=llm),
            "BM25PlusReranker": BM25PlusReranker(reranker=reranker, llm=llm),
            "StandardCRAG": StandardCRAG(embedder=embedder, reranker=reranker, llm=llm),
            "RecencyWeightedRAG": RecencyWeightedRAG(embedder=embedder, reranker=reranker, llm=llm),
            "GraphRAGLite": GraphRAGLiteBaseline(embedder=embedder, llm=llm),
        }

    index_stats_map: Dict[str, Any] = {}
    print("\n=== [Indexing Phase] Indexing Corpus Across Active Systems ===", flush=True)
    if reuse_ready and args.dataset == "pkm_evobench":
        cd_idx = chronodebias.index_from_corpus_dir(force_full_rebuild=False)
    else:
        cd_idx = chronodebias.index(bundle.documents, bundle.graph_edges)
    index_stats_map["ChronoDebias"] = cd_idx.to_dict()
    print(f"  [ChronoDebias     ] {cd_idx.num_docs} docs | {cd_idx.num_chunks} chunks | {cd_idx.num_edges} edges | {cd_idx.elapsed_ms:.1f}ms", flush=True)

    for b_name, b_sys in baselines.items():
        st = b_sys.index(bundle.documents, bundle.graph_edges)
        index_stats_map[b_name] = st.to_dict()
        print(f"  [{b_name:<17}] {st.num_docs} docs | {st.num_chunks} chunks | {st.num_edges} edges | {st.elapsed_ms:.1f}ms", flush=True)

    # Pre-embed all queries in batched calls when disk cache is enabled (much faster than 1-by-1 HTTP calls)
    if enable_memo and qa_dicts:
        t_qpre = time.perf_counter()
        _ = embedder.embed_texts([q["query"] for q in qa_dicts])
        print(f"  [QueryPreEmbed    ] {len(qa_dicts)} queries cached in {(time.perf_counter()-t_qpre)*1000:.1f}ms", flush=True)

    # 4. Run Requested Experiments
    results_bundle: Dict[str, Any] = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "dataset": bundle.name,
            "dataset_summary": bundle.summary(),
            "mode": args.mode,
            "skip_llm": skip_llm,
            "n_queries_evaluated": len(qa_dicts),
            "embedder": embedder_label,
            "reranker": reranker_label,
            "llm_model": llm.model if not skip_llm else "skipped_retrieval_only",
            "judge": judge.metadata() if judge else None,
            "hardware": hw,
            "experiments_run": exp_nums,
            "index_stats": index_stats_map,
        }
    }

    try:
        if 1 in exp_nums or 6 in exp_nums:
            exp1 = run_exp1_main_comparison(bundle, qa_dicts, doc_in_degrees, baselines, chronodebias, skip_llm, judge)
            results_bundle["exp1"] = exp1
            (out_dir / "exp1_main_comparison.json").write_text(
                json.dumps(exp1, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

        if 2 in exp_nums:
            exp2 = run_exp2_ablation(bundle, qa_dicts, doc_in_degrees, chronodebias, skip_llm, judge)
            results_bundle["exp2"] = exp2
            (out_dir / "exp2_ablation.json").write_text(
                json.dumps(exp2, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

        if 3 in exp_nums:
            exp3 = run_exp3_hub_bias(
                bundle, qa_dicts, doc_in_degrees, baselines, chronodebias,
                exp1_cache=results_bundle.get("exp1"), exp2_cache=results_bundle.get("exp2"),
            )
            results_bundle["exp3"] = exp3
            (out_dir / "exp3_hub_bias.json").write_text(
                json.dumps(exp3, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

        if 4 in exp_nums:
            exp4 = run_exp4_temporal_robustness(
                bundle, qa_dicts, doc_in_degrees, baselines, chronodebias, skip_llm,
                exp1_cache=results_bundle.get("exp1"), exp2_cache=results_bundle.get("exp2"),
            )
            results_bundle["exp4"] = exp4
            (out_dir / "exp4_temporal_robustness.json").write_text(
                json.dumps(exp4, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

        if 5 in exp_nums:
            exp5 = run_exp5_efficiency_pareto(
                bundle, qa_dicts, doc_in_degrees, cfg, embedder, reranker, llm, chronodebias, skip_llm,
                exp1_cache=results_bundle.get("exp1"),
                standard_model=args.standard_model, mid_model=args.mid_model, flagship_model=args.flagship_model,
            )
            results_bundle["exp5"] = exp5
            (out_dir / "exp5_efficiency_pareto.json").write_text(
                json.dumps(exp5, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

        if 6 in exp_nums:
            exp6 = run_exp6_error_taxonomy_and_cases(bundle, qa_dicts, results_bundle["exp1"])
            results_bundle["exp6"] = exp6
            (out_dir / "exp6_error_taxonomy.json").write_text(
                json.dumps(exp6, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            (out_dir / "exp6_case_studies.json").write_text(
                json.dumps(exp6["case_studies"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

        # Save master manifest (excluding bulky raw_system_outputs already inside exp1_main_comparison.json)
        if isinstance(embedder, DiskCachedEmbedder):
            results_bundle["meta"]["embedder_cache_stats"] = embedder.stats()
        if isinstance(reranker, MemoizedRerankerProxy):
            results_bundle["meta"]["reranker_memo_stats"] = reranker.stats()
        manifest = {
            "meta": results_bundle["meta"],
            "available_files": sorted(p.name for p in out_dir.glob("exp*.json")),
        }
        (out_dir / "paper_experiments_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        # Export publication-ready LaTeX tables
        tex_paths = export_latex_tables(results_bundle, tables_dir)
        print("\n=== [Done] Exported LaTeX Tables ===", flush=True)
        for tp in tex_paths:
            print(f"  - {tp}", flush=True)
    finally:
        chronodebias.close()
        if not args.reuse_index:
            shutil.rmtree(storage_root, ignore_errors=True)


if __name__ == "__main__":
    main()
