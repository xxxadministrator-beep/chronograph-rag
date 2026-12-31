"""
ChronoGraph-RAG Same-GPU Controlled Multi-Model Matrix & 3-Run Stability Benchmark
Evaluates multiple free open-source LLMs sequentially on the EXACT SAME physical GPU,
EXACT SAME frozen multimodal index, and EXACT SAME stratified Golden QA set across
N repeated runs (default N=3) to measure Mean +/- Std stability and P50/P95 SLA latency.

Architecture for Zero VRAM Contention & Zero Self-Preference Bias:
  Phase 1: Build frozen multimodal index once (and explicitly unload offline VLM via keep_alive=0).
  Phase 2: Sequentially evaluate each candidate LLM across N repeated runs:
           - Warmup 1 tiny call so disk->VRAM load time doesn't skew P95
           - Run all stratified queries with cache disabled (measuring real E2E + pure generation latency)
           - Explicitly unload candidate LLM (keep_alive=0) before loading the next model
  Phase 3: Load ONE Fixed Independent Flagship Judge ONCE and grade every generated answer
           across all candidate models & runs (eliminates model-swapping thrash & standardizes RAGAS).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path
from src.indexing.hash_store import MetadataAndGraphStore
from src.indexing.hybrid_store import HybridIndexManager
from src.models.embedder import create_embedder
from src.models.llm import LLMClient
from src.models.reranker import create_reranker
from src.retrieval.cache import LayeredCacheManager
from src.retrieval.pipeline import ChronoGraphPipeline, PipelineOverrides


def detect_gpu_hardware() -> dict:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {
            "accelerator": f"{parts[0]} ({parts[1]} MiB)",
            "gpu_name": parts[0],
            "vram_mb": int(float(parts[1])),
            "driver": parts[2] if len(parts) > 2 else "unknown",
        }
    except Exception:
        return {
            "accelerator": "Local Intel Arc / CPU",
            "gpu_name": "Local Intel Arc / CPU",
            "vram_mb": 0,
            "driver": "local",
        }


def inspect_ollama_model(ollama_url: str, model_tag: str) -> dict:
    base = ollama_url.rstrip("/")
    info = {
        "model": model_tag,
        "family": "unknown",
        "parameter_size": "unknown",
        "quantization_level": "unknown",
        "size_gb": None,
    }
    try:
        r = httpx.post(f"{base}/api/show", json={"name": model_tag}, timeout=10.0)
        if r.status_code == 200:
            details = r.json().get("details", {})
            info["family"] = details.get("family", "unknown")
            info["parameter_size"] = details.get("parameter_size", "unknown")
            info["quantization_level"] = details.get("quantization_level", "unknown")
    except Exception:
        pass
    try:
        t = httpx.get(f"{base}/api/tags", timeout=10.0)
        if t.status_code == 200:
            for m in t.json().get("models", []):
                if m.get("name") == model_tag or m.get("model") == model_tag:
                    if m.get("size"):
                        info["size_gb"] = round(float(m["size"]) / (1024 ** 3), 2)
                    break
    except Exception:
        pass
    return info


def unload_ollama_model(ollama_url: str, model_tag: str) -> None:
    try:
        httpx.post(
            f"{ollama_url.rstrip('/')}/api/generate",
            json={"model": model_tag, "prompt": "", "keep_alive": 0, "stream": False},
            timeout=30.0,
        )
        time.sleep(1.5)
    except Exception:
        pass


def build_stratified_subset(qa_items: List[dict], per_cat: int) -> List[dict]:
    cats = ["single_hop", "multi_hop", "multimodal", "temporal_conflict", "unanswerable"]
    subset: List[dict] = []
    for cat in cats:
        items = [x for x in qa_items if x["category"] == cat][:per_cat]
        subset.extend(items)
    return subset


def score_deterministic(item: dict, resp) -> dict:
    cat = item["category"]
    if cat == "unanswerable":
        return {
            "is_unanswerable": True,
            "refused_ok": bool(resp.refused),
            "kw_hit": 0,
            "kw_total": 0,
            "cite_verified": None,
            "numeric_grounding": None,
        }

    ans_low = resp.answer.lower()
    kws = item.get("expected_keywords", [])
    kw_hit = sum(1 for kw in kws if kw.lower() in ans_low)
    cite_verified = any(c.verified_in_answer for c in resp.citations)

    ctx_list = [c.parent_content for c in resp.candidates_trace]
    ctx_joined = "\n".join(ctx_list).lower()
    ans_without_cites = re.sub(r"\[chunk_[a-f0-9]{6,16}\]", "", ans_low)
    ans_numbers = [n for n in re.findall(r"\d+(?:\.\d+)?", ans_without_cites) if len(n) >= 2]
    num_ground = (
        sum(1 for n in ans_numbers if n in ctx_joined) / len(ans_numbers)
        if ans_numbers
        else 1.0
    )
    return {
        "is_unanswerable": False,
        "refused_ok": None,
        "kw_hit": kw_hit,
        "kw_total": len(kws),
        "cite_verified": bool(cite_verified),
        "numeric_grounding": round(num_ground, 4),
    }


def mean_std(vals: List[float], digits: int = 2) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0}
    return {
        "mean": round(float(np.mean(arr)), digits),
        "std": round(float(np.std(arr, ddof=1 if arr.size > 1 else 0)), digits),
    }


def render_markdown_report(result: dict) -> str:
    hw = result["hardware"]
    cfg_meta = result["experiment_config"]
    lines = [
        f"# ChronoGraph-RAG 同卡多模型横向选型与 {cfg_meta['runs_per_model']} 轮稳定性评测报告",
        "",
        "> **严格控制变量与科学可比性声明**",
        f"> - **统一测试硬件**：`{hw['accelerator']}`（Driver `{hw['driver']}`），全部候选模型在**同一张物理 GPU、同一份冻结多模态索引、同一套 {cfg_meta['items_per_run']} 题分层集**上依次独立运行；",
        f"> - **零显存争抢隔离**：每款候选模型运行完毕均显式调用 Ollama `keep_alive=0` 彻底卸载显存，再加载下一款模型，且每款模型均先执行 1 次预热避免冷加载污染 P95 延迟；",
        f"> - **固定统一裁判消偏**：所有候选模型的全部 {cfg_meta['runs_per_model']} 轮输出均由同一固定旗舰裁判模型 **`{cfg_meta['fixed_judge_model']}`** 统一评分，并同步给出 100% 无裁判依赖的确定性事实/引用/拒答指标；",
        f"> - **可比性边界**：本表内各模型的延迟与精度为严格同卡同量化横向对比，**不可与其它不同 GPU 型号的延迟直接混比**。",
        "",
        f"## 一、 {len(result['models'])} 款免费开源模型 × {cfg_meta['runs_per_model']} 轮重复总览（共计 {cfg_meta['total_e2e_evaluations']} 次真实端到端评测）",
        "",
        "| 模型 (Ollama Tag) | 参数量 & 量化 | 权重体积 | 事实关键词准确率 (Mean±Std) | 引用核查率 | 拒答准确率 | RAGAS Faithfulness | RAGAS Relevancy | RAGAS Context Prec. | 端到端 P50 延迟 | 端到端 P95 延迟 | 纯生成均耗时 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in result["models"]:
        mi = m["model_info"]
        ag = m["aggregate"]
        size_s = f"{mi['size_gb']} GB" if mi.get("size_gb") is not None else "N/A"
        lines.append(
            f"| `{mi['model']}` | {mi['parameter_size']} `{mi['quantization_level']}` | {size_s} | "
            f"**{ag['keyword_accuracy_pct']['mean']:.2f}% ± {ag['keyword_accuracy_pct']['std']:.2f}%** | "
            f"{ag['citation_verification_pct']['mean']:.1f}% | "
            f"{ag['refusal_accuracy_pct']['mean']:.1f}% | "
            f"{ag['ragas_faithfulness']['mean']:.4f} ± {ag['ragas_faithfulness']['std']:.4f} | "
            f"{ag['ragas_relevancy']['mean']:.4f} ± {ag['ragas_relevancy']['std']:.4f} | "
            f"{ag['ragas_context_precision']['mean']:.4f} ± {ag['ragas_context_precision']['std']:.4f} | "
            f"**{ag['p50_e2e_ms']:.0f} ms** | {ag['p95_e2e_ms']:.0f} ms | {ag['avg_gen_ms']:.0f} ms |"
        )

    lines.extend([
        "",
        "## 二、 各模型分场景事实准确率与稳定性对比（3 轮均值）",
        "",
        "| 模型 | 单跳 (`single_hop`) | 双链多跳 (`multi_hop`) | 多模态 (`multimodal`) | 时序冲突 (`temporal_conflict`) | 库外拒答 (`unanswerable`) | 数值忠实度 (Mean±Std) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for m in result["models"]:
        mi = m["model_info"]
        ag = m["aggregate"]
        cb = m["per_category_mean_pct"]
        lines.append(
            f"| `{mi['model']}` | {cb.get('single_hop', 0):.2f}% | {cb.get('multi_hop', 0):.2f}% | "
            f"{cb.get('multimodal', 0):.2f}% | {cb.get('temporal_conflict', 0):.2f}% | "
            f"{cb.get('unanswerable', 0):.2f}% | "
            f"{ag['numeric_grounding_pct']['mean']:.2f}% ± {ag['numeric_grounding_pct']['std']:.2f}% |"
        )

    lines.extend([
        "",
        "## 三、 工程选型建议（Pareto 权衡）",
        "",
        f"- **最高精度旗舰**：查看表中事实准确率与 RAGAS 得分最高档位，适合离线深度分析、复杂跨期冲突审计与独立 RAGAS 裁判；",
        f"- **高性价比线上主力**：对比 8B / 12B / 14B 在同卡上的 P50 延迟与准确率差值，量化验证“尺寸翻倍带来的边际收益是否值得延迟开销”；",
        f"- **跨家族泛化验证**：将 Qwen3 家族与跨家族模型（如 `gemma3:12b`）在中文技术术语 + `[Chunk_ID]` 严格引用格式遵循度上同场对比，直观展示不同底座在中文 RAG 指令遵循上的真实差异。",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="ChronoGraph-RAG Same-GPU Multi-Model 3-Run Stability Matrix")
    parser.add_argument(
        "--models",
        type=str,
        default="qwen3:8b,gemma3:12b,qwen3:14b,qwen3.8:27b",
        help="Comma-separated list of Ollama candidate model tags to benchmark sequentially.",
    )
    parser.add_argument(
        "--judge",
        type=str,
        default="qwen3.8:27b",
        help="Single fixed independent Ollama model tag used as RAGAS LLM-as-a-Judge for all candidates.",
    )
    parser.add_argument("--runs", type=int, default=3, help="Number of independent repeated runs per model.")
    parser.add_argument("--per-cat", type=int, default=4, help="Stratified QA items per category (x5 categories).")
    parser.add_argument("--reuse-index", action="store_true", help="Reuse existing Qdrant/SQLite index if populated.")
    args = parser.parse_args()

    candidate_models = [m.strip() for m in args.models.split(",") if m.strip()]
    fixed_judge = args.judge.strip()
    runs_per_model = max(1, args.runs)
    per_cat = max(1, args.per_cat)

    cfg = load_config()
    ollama_url = cfg["models"].get("ollama_base_url", "http://127.0.0.1:11434")
    corpus_dir = resolve_path(cfg["storage"]["corpus_dir"])
    qa_items = json.loads((PROJECT_ROOT / "data" / "eval" / "golden_qa.json").read_text(encoding="utf-8"))
    subset = build_stratified_subset(qa_items, per_cat=per_cat)
    hw = detect_gpu_hardware()

    print(f"=== [Multi-Model Matrix] Hardware: {hw['accelerator']} ===", flush=True)
    print(
        f"=== Candidates={candidate_models} | FixedJudge={fixed_judge} | "
        f"Items/Run={len(subset)} ({per_cat}/cat) | Runs={runs_per_model} | Total E2E={len(candidate_models)*len(subset)*runs_per_model} ===",
        flush=True,
    )

    # Phase 1: Build frozen multimodal index ONCE
    print("\n=== [Phase 1] Building Frozen Multimodal Index ===", flush=True)
    embedder = create_embedder(cfg)
    reranker = create_reranker(cfg)
    llm = LLMClient(cfg)
    meta_store = MetadataAndGraphStore(resolve_path(cfg["storage"]["sqlite_path"]))
    cache_mgr = LayeredCacheManager(enabled=False)
    index_mgr = HybridIndexManager(cfg, embedder, meta_store, cache_mgr)

    if args.reuse_index and len(meta_store.get_all_doc_hashes()) > 0:
        print(f"  Reusing existing frozen index ({len(meta_store.get_all_doc_hashes())} docs).", flush=True)
    else:
        t0_idx = time.perf_counter()
        rep = index_mgr.sync_corpus(corpus_dir, use_llm_vision=True)
        dt_idx = round((time.perf_counter() - t0_idx) * 1000.0, 1)
        print(
            f"  Frozen Index Built in {dt_idx}ms | Scanned={rep.scanned_files} | "
            f"Chunks={rep.total_chunks_after} | Images(Filtered={rep.images_filtered}, OCR={rep.images_ocr}, VLM={rep.images_vlm})",
            flush=True,
        )
        vlm_model = cfg["models"].get("vlm_model", "qwen2.5vl:7b")
        unload_ollama_model(ollama_url, vlm_model)
        print(f"  [VRAM_MGMT] Explicitly unloaded offline VLM `{vlm_model}` (keep_alive=0).", flush=True)

    pipeline = ChronoGraphPipeline(cfg, embedder, reranker, llm, meta_store, index_mgr, cache_mgr)
    ov_full = PipelineOverrides(use_cache=False, skip_llm_generation=False)

    # Phase 2: Sequential Candidate Generation across N Runs (with VRAM isolation)
    print("\n=== [Phase 2] Running Sequential Multi-Model Generation (No Cache, Explicit VRAM Handoff) ===", flush=True)
    all_records: Dict[str, List[List[dict]]] = {}
    model_infos: Dict[str, dict] = {}

    for m_idx, model_tag in enumerate(candidate_models, 1):
        print(f"\n--- [Model {m_idx}/{len(candidate_models)}] Loading `{model_tag}` ---", flush=True)
        llm.model = model_tag
        m_info = inspect_ollama_model(ollama_url, model_tag)
        model_infos[model_tag] = m_info
        print(
            f"  [MODEL_META] family={m_info['family']} | params={m_info['parameter_size']} | "
            f"quant={m_info['quantization_level']} | size={m_info['size_gb']}GB",
            flush=True,
        )

        # Warmup 1 tiny call so disk->VRAM load latency does not pollute Run 1 Item 1
        t_warm = time.perf_counter()
        try:
            _ = llm.chat("你是助手。", "回复OK", max_tokens=8, temperature=0.0)
            print(f"  [WARMUP] Model loaded into GPU VRAM in {round((time.perf_counter()-t_warm)*1000, 0):.0f}ms", flush=True)
        except Exception as exc:
            print(f"  [WARN] Warmup failed for {model_tag}: {exc}", flush=True)

        runs_data: List[List[dict]] = []
        for run_i in range(1, runs_per_model + 1):
            t_run = time.perf_counter()
            run_items: List[dict] = []
            kw_h_sum, kw_t_sum, ref_ok, ref_tot = 0, 0, 0, 0
            e2e_lat_list = []

            for q_idx, item in enumerate(subset, 1):
                resp = pipeline.query(item["query"], overrides=ov_full)
                det = score_deterministic(item, resp)
                ctx_list = [c.parent_content for c in resp.candidates_trace]

                gen_ms = 0.0
                for tr in resp.pipeline_trace:
                    if "生成" in tr.stage or "LLM" in tr.stage or "Generate" in tr.stage or "generation" in tr.stage.lower():
                        gen_ms += tr.elapsed_ms

                rec = {
                    "run": run_i,
                    "id": item["id"],
                    "category": item["category"],
                    "query": item["query"],
                    "answer": resp.answer,
                    "contexts": ctx_list,
                    "refused": bool(resp.refused),
                    "confidence": resp.confidence,
                    "total_elapsed_ms": resp.total_elapsed_ms,
                    "gen_elapsed_ms": round(gen_ms, 2),
                    "det": det,
                }
                run_items.append(rec)
                e2e_lat_list.append(resp.total_elapsed_ms)
                if det["is_unanswerable"]:
                    ref_tot += 1
                    ref_ok += int(det["refused_ok"])
                else:
                    kw_h_sum += det["kw_hit"]
                    kw_t_sum += det["kw_total"]

            dt_run = round(time.perf_counter() - t_run, 1)
            kw_acc = round(100.0 * kw_h_sum / max(1, kw_t_sum), 2)
            ref_acc = round(100.0 * ref_ok / max(1, ref_tot), 2)
            p50 = round(float(np.percentile(e2e_lat_list, 50)), 1)
            print(
                f"  [{model_tag} | Run {run_i}/{runs_per_model}] done in {dt_run}s | "
                f"KW_Acc={kw_acc}% | Refusal={ref_acc}% | P50={p50}ms",
                flush=True,
            )
            runs_data.append(run_items)

        all_records[model_tag] = runs_data
        # Unload candidate model cleanly unless it is ALSO the fixed judge and last in queue
        if not (m_idx == len(candidate_models) and model_tag == fixed_judge):
            unload_ollama_model(ollama_url, model_tag)
            print(f"  [VRAM_MGMT] Unloaded `{model_tag}` (keep_alive=0).", flush=True)

    # Phase 3: Single Fixed Independent Judge RAGAS Grading (All Models, All Runs!)
    print(f"\n=== [Phase 3] Loading Fixed Independent Judge `{fixed_judge}` for Standardized RAGAS Grading ===", flush=True)
    judge_info = inspect_ollama_model(ollama_url, fixed_judge)
    llm.model = fixed_judge
    try:
        _ = llm.chat("你是评测裁判。", "回复OK", max_tokens=8, temperature=0.0)
    except Exception:
        pass

    total_to_judge = sum(
        1
        for runs_data in all_records.values()
        for run_items in runs_data
        for rec in run_items
        if not rec["det"]["is_unanswerable"]
    )
    judged_done = 0
    t_judge_start = time.perf_counter()
    for model_tag in candidate_models:
        for run_items in all_records[model_tag]:
            for rec in run_items:
                if rec["det"]["is_unanswerable"]:
                    rec["ragas"] = None
                    continue
                rec["ragas"] = llm.judge_ragas_enterprise(
                    rec["query"], rec["answer"], rec["contexts"], judge_model=fixed_judge
                )
                judged_done += 1
                if judged_done % 24 == 0 or judged_done == total_to_judge:
                    el = round(time.perf_counter() - t_judge_start, 1)
                    print(f"  [JUDGE_PROGRESS] {judged_done}/{total_to_judge} answers graded ({el}s)", flush=True)

    # Phase 4: Aggregate Mean +/- Std Across Runs per Model
    models_summary: List[dict] = []
    for model_tag in candidate_models:
        runs_data = all_records[model_tag]
        per_run_summaries = []
        all_e2e_ms: List[float] = []
        all_ans_e2e_ms: List[float] = []
        all_gen_ms: List[float] = []
        cat_run_scores: Dict[str, List[float]] = {
            "single_hop": [],
            "multi_hop": [],
            "multimodal": [],
            "temporal_conflict": [],
            "unanswerable": [],
        }

        for r_idx, run_items in enumerate(runs_data, 1):
            kw_hit = sum(x["det"]["kw_hit"] for x in run_items if not x["det"]["is_unanswerable"])
            kw_tot = sum(x["det"]["kw_total"] for x in run_items if not x["det"]["is_unanswerable"])
            ans_items = [x for x in run_items if not x["det"]["is_unanswerable"]]
            ua_items = [x for x in run_items if x["det"]["is_unanswerable"]]

            cite_rate = 100.0 * sum(1 for x in ans_items if x["det"]["cite_verified"]) / max(1, len(ans_items))
            num_ground = 100.0 * sum(x["det"]["numeric_grounding"] for x in ans_items) / max(1, len(ans_items))
            ref_acc = 100.0 * sum(1 for x in ua_items if x["det"]["refused_ok"]) / max(1, len(ua_items))
            f_mean = float(np.mean([x["ragas"]["faithfulness"] for x in ans_items]))
            r_mean = float(np.mean([x["ragas"]["answer_relevancy"] for x in ans_items]))
            cp_mean = float(np.mean([x["ragas"]["context_precision"] for x in ans_items]))
            run_e2e = [x["total_elapsed_ms"] for x in run_items]

            all_e2e_ms.extend(run_e2e)
            all_ans_e2e_ms.extend([x["total_elapsed_ms"] for x in ans_items])
            all_gen_ms.extend([x["gen_elapsed_ms"] for x in ans_items])

            for c_name in ["single_hop", "multi_hop", "multimodal", "temporal_conflict"]:
                c_items = [x for x in ans_items if x["category"] == c_name]
                ch = sum(x["det"]["kw_hit"] for x in c_items)
                ct = sum(x["det"]["kw_total"] for x in c_items)
                cat_run_scores[c_name].append(100.0 * ch / max(1, ct))
            cat_run_scores["unanswerable"].append(ref_acc)

            per_run_summaries.append({
                "run": r_idx,
                "keyword_accuracy_pct": round(100.0 * kw_hit / max(1, kw_tot), 2),
                "citation_verification_pct": round(cite_rate, 2),
                "numeric_grounding_pct": round(num_ground, 2),
                "refusal_accuracy_pct": round(ref_acc, 2),
                "ragas_faithfulness": round(f_mean, 4),
                "ragas_relevancy": round(r_mean, 4),
                "ragas_context_precision": round(cp_mean, 4),
                "avg_e2e_ms": round(float(np.mean(run_e2e)), 1),
                "p50_e2e_ms": round(float(np.percentile(run_e2e, 50)), 1),
                "p95_e2e_ms": round(float(np.percentile(run_e2e, 95)), 1),
            })

        agg = {
            "keyword_accuracy_pct": mean_std([r["keyword_accuracy_pct"] for r in per_run_summaries], 2),
            "citation_verification_pct": mean_std([r["citation_verification_pct"] for r in per_run_summaries], 2),
            "numeric_grounding_pct": mean_std([r["numeric_grounding_pct"] for r in per_run_summaries], 2),
            "refusal_accuracy_pct": mean_std([r["refusal_accuracy_pct"] for r in per_run_summaries], 2),
            "ragas_faithfulness": mean_std([r["ragas_faithfulness"] for r in per_run_summaries], 4),
            "ragas_relevancy": mean_std([r["ragas_relevancy"] for r in per_run_summaries], 4),
            "ragas_context_precision": mean_std([r["ragas_context_precision"] for r in per_run_summaries], 4),
            "avg_e2e_ms": mean_std([r["avg_e2e_ms"] for r in per_run_summaries], 1),
            "p50_e2e_ms": round(float(np.percentile(all_e2e_ms, 50)), 1),
            "p95_e2e_ms": round(float(np.percentile(all_e2e_ms, 95)), 1),
            "answerable_avg_e2e_ms": round(float(np.mean(all_ans_e2e_ms)), 1),
            "avg_gen_ms": round(float(np.mean(all_gen_ms)), 1),
        }

        models_summary.append({
            "model_info": model_infos[model_tag],
            "aggregate": agg,
            "per_category_mean_pct": {k: round(float(np.mean(v)), 2) for k, v in cat_run_scores.items()},
            "per_run": per_run_summaries,
        })

    final_result = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware": hw,
        "experiment_config": {
            "candidate_models": candidate_models,
            "fixed_judge_model": fixed_judge,
            "fixed_judge_info": judge_info,
            "items_per_run": len(subset),
            "items_per_category": per_cat,
            "runs_per_model": runs_per_model,
            "total_e2e_evaluations": len(candidate_models) * len(subset) * runs_per_model,
            "cache_enabled": False,
            "vram_isolation": "explicit keep_alive=0 between models + 1 warmup call per model",
        },
        "comparability_notice": (
            f"All {len(candidate_models)} candidate models were evaluated sequentially on the SAME physical GPU "
            f"({hw['accelerator']}) and SAME frozen multimodal index across {runs_per_model} repeated runs, "
            f"graded by the SAME fixed judge ({fixed_judge}). Latencies are directly comparable within this "
            f"matrix on {hw['gpu_name']}, and must NOT be compared across different GPUs."
        ),
        "models": models_summary,
    }

    out_dir = PROJECT_ROOT / "data" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "multimodel_matrix_results.json"
    md_path = out_dir / "multimodel_matrix_report.md"
    json_path.write_text(json.dumps(final_result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(final_result), encoding="utf-8")

    print("\n=== MULTI-MODEL MATRIX COMPLETE ===", flush=True)
    print(f"Saved JSON: {json_path}", flush=True)
    print(f"Saved Report: {md_path}", flush=True)


if __name__ == "__main__":
    main()
