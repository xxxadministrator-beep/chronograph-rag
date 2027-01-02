"""
One-Click Paper Synchronization & Overleaf Bundle Builder for ChronoDebias (IP&M / KBS).

Reads verified experiment JSON logs from `data/eval/paper_results/` (including optional
cloud A100/L4 E2E generation + heterogeneous judge runs, public MultiHop-RAG / TimeQA runs,
and aggregated dual-annotator human evaluation JSON) and deterministically:
  1. Updates `paper/tables/table_exp1_main.tex`, `table_exp5_efficiency.tex`, and
     `table_human_eval.tex` whenever E2E / Pareto / Human metrics are present (preserving
     explicit `\\tbd{A100 E2E}` / `\\tbd{Human Eval}` placeholders whenever absent — NEVER
     fabricating numbers).
  2. Runs a full static LaTeX + BibTeX + figure integrity check across `paper/`.
  3. Packages `paper/` cleanly into an Overleaf-ready `.zip` archive (`paper_overleaf_bundle.zip`)
     containing `main.tex`, `references.bib`, `sections/*.tex`, `tables/*.tex`, and
     `figures/*.pdf` (excluding large PNG previews and build artifacts).

Usage:
  python scripts/sync_paper_from_results.py --pack-zip
  python scripts/sync_paper_from_results.py --results-dir data/eval/paper_results --human-agg-json data/eval/paper_results/human_eval_aggregate.json --pack-zip
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt_cite_pr(summary: Dict[str, Any]) -> str:
    p = summary.get("citation_precision")
    r = summary.get("citation_recall")
    if p is None or r is None:
        return r"\tbd{A100 E2E}"
    return f"{p*100:.1f}/{r*100:.1f}"


def _fmt_judge_faith(summary: Dict[str, Any]) -> str:
    jf = summary.get("judge_faithfulness")
    if jf is None:
        return r"\tbd{A100 E2E}"
    return f"{jf:.3f}"


def sync_table_exp1(results_dir: Path, paper_dir: Path) -> Tuple[bool, str]:
    """Updates E2E Cite P/R and Judge Faithfulness columns in table_exp1_main.tex if present."""
    e1 = _load_json(results_dir / "exp1_main_comparison.json")
    if not e1:
        return False, "exp1_main_comparison.json not found; skipped"

    e1_mh = _load_json(results_dir / "public_multihop_rag" / "exp1_main_comparison.json")
    e1_tq = _load_json(results_dir / "public_timeqa" / "exp1_main_comparison.json")

    def _sig_mark(sig_map: Dict[str, Any], sys_name: str, metric: str, higher_is_better: bool = True) -> str:
        entry = sig_map.get(sys_name, {}).get(metric)
        if not entry:
            return ""
        delta = float(entry.get("delta", 0.0))
        improved = (delta > 0) if higher_is_better else (delta < 0)
        mark = entry.get("sig_both", "")
        if improved and mark:
            return f"$^{{{mark}}}$"
        return ""

    systems = e1["systems"]
    sig_pkm = e1.get("significance_chronodebias_vs_baselines", {})

    def _pkm_row(label: str, key: str, bold_row: bool = False) -> str:
        s = systems[key]["summary"]
        temp_macro = (
            s["explicit_latest_retrieval_acc"]
            + s["implicit_latest_retrieval_acc"]
            + s["historical_retrieval_acc"]
            + s["diachronic_retrieval_acc"]
        ) / 4.0
        h1 = f"{s['hit_at_1']*100:.1f}" + ("" if bold_row else _sig_mark(sig_pkm, key, "hit_at_1", True))
        h5 = f"{s['hit_at_5']*100:.1f}" + ("" if bold_row else _sig_mark(sig_pkm, key, "hit_at_5", True))
        mrr = f"{s['mrr_at_5']:.3f}" + ("" if bold_row else _sig_mark(sig_pkm, key, "mrr_at_5", True))
        mh = f"{s['multihop_full_recall_at_5']*100:.1f}"
        hub = f"{s['hub_fp_ratio']*100:.1f}"
        tm = f"{temp_macro*100:.1f}" + ("" if bold_row else _sig_mark(sig_pkm, key, "temporal_retrieval_acc", True))
        ab = f"{s['abstention_f1']:.3f}"
        cite = _fmt_cite_pr(s)
        jf = _fmt_judge_faith(s)
        if bold_row:
            return (
                f"\\textbf{{{label}}} & \\textbf{{{h1}}} & \\textbf{{{h5}}} & \\textbf{{{mrr}}} & "
                f"\\textbf{{{mh}}} & {hub} & \\textbf{{{tm}}} & \\textbf{{{ab}}} & {cite} & {jf} \\\\"
            )
        if key == "BM25PlusReranker":
            hub = f"\\textbf{{{hub}}}"
        return f"{label} & {h1} & {h5} & {mrr} & {mh} & {hub} & {tm} & {ab} & {cite} & {jf} \\\\"

    lines = [
        "% Auto-synced by scripts/sync_paper_from_results.py (verified BGE-M3 + ONNX runs)",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Main benchmark comparison on \bench{} ($N=480$), MultiHop-RAG ($N=80$ stratified, 104 news articles), and TimeQA ($N=80$ stratified, 1,268 timestamped Wikipedia passages) using \texttt{BGE-M3} + ONNX \texttt{bge-reranker-base} (Exp~1). In Panel~A, superscripts $^{*}$ ($p<0.05$) and $^{**}$ ($p<0.01$) denote statistically significant improvements of \sys{} over each baseline confirmed by both paired $t$-test and Wilcoxon signed-rank test.}",
        r"\label{tab:exp1_main}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabular}{@{}lccccccccc@{}}",
        r"\toprule",
        r"\textbf{System / Baseline} & \textbf{Hit@1} & \textbf{Hit@5} & \textbf{MRR@5} & \textbf{MH-Rec@5} & \textbf{Hub FP$\downarrow$} & \textbf{Temp Macro} & \textbf{Abstain F1} & \textbf{Cite P/R} & \textbf{Judge Faith.} \\",
        r"\midrule",
        r"\multicolumn{10}{l}{\textit{Panel A: \bench{} ($N=480$ Stratified Multimodal Evolving-PKG Queries; Real \texttt{BGE-M3} + ONNX)}} \\",
        _pkm_row("Naive Dense RAG", "NaiveDenseRAG"),
        _pkm_row("BM25 + Cross-Encoder", "BM25PlusReranker"),
        _pkm_row(r"Standard CRAG \citep{yan2024crag}", "StandardCRAG"),
        _pkm_row("Recency-Weighted RAG", "RecencyWeightedRAG"),
        _pkm_row("GraphRAG-Lite", "GraphRAGLite"),
        _pkm_row(r"\sys{} (Ours)", "ChronoDebias", bold_row=True),
        r"\midrule",
        r"\multicolumn{10}{l}{\textit{Panel B: Public External Validity Benchmarks (Real \texttt{BGE-M3} + ONNX; Stratified $N=80$ Validation Subsets)}} \\",
    ]

    if e1_mh:
        mh_sys = e1_mh["systems"]
        for lbl, k, best_ret, best_hub, best_ab in [
            ("MultiHop-RAG: BM25 + Cross-Encoder", "BM25PlusReranker", True, False, False),
            ("MultiHop-RAG: Standard CRAG", "StandardCRAG", False, True, True),
            (r"MultiHop-RAG: \textbf{\sys{} (Ours)}$^{\dagger}$", "ChronoDebias", False, False, False),
        ]:
            s = mh_sys[k]["summary"]
            h1 = f"\\textbf{{{s['hit_at_1']*100:.1f}}}" if best_ret else f"{s['hit_at_1']*100:.1f}"
            h5 = f"\\textbf{{{s['hit_at_5']*100:.1f}}}" if best_ret else f"{s['hit_at_5']*100:.1f}"
            mrr = f"\\textbf{{{s['mrr_at_5']:.3f}}}" if best_ret else f"{s['mrr_at_5']:.3f}"
            mhr = f"\\textbf{{{s['multihop_full_recall_at_5']*100:.1f}}}" if best_ret else f"{s['multihop_full_recall_at_5']*100:.1f}"
            hub = f"\\textbf{{{s['hub_fp_ratio']*100:.1f}}}" if best_hub else f"{s['hub_fp_ratio']*100:.1f}"
            ab = f"\\textbf{{{s['abstention_f1']:.3f}}}" if best_ab else f"{s['abstention_f1']:.3f}"
            lines.append(f"{lbl} & {h1} & {h5} & {mrr} & {mhr} & {hub} & --- & {ab} & {_fmt_cite_pr(s)} & {_fmt_judge_faith(s)} \\\\")
        lines.append(r"\addlinespace[2pt]")

    if e1_tq:
        tq_sys = e1_tq["systems"]
        tq_sig = e1_tq.get("significance_chronodebias_vs_baselines", {})
        for lbl, k, is_cd in [
            ("TimeQA: Naive Dense / GraphRAG-Lite", "NaiveDenseRAG", False),
            ("TimeQA: Recency-Weighted RAG", "RecencyWeightedRAG", False),
            (r"TimeQA: \textbf{\sys{} (Ours)}", "ChronoDebias", True),
        ]:
            s = tq_sys[k]["summary"]
            t3 = (s["implicit_latest_retrieval_acc"] + s["historical_retrieval_acc"] + s["diachronic_retrieval_acc"]) / 3.0
            h1 = f"\\textbf{{{s['hit_at_1']*100:.1f}}}" if k == "NaiveDenseRAG" else f"{s['hit_at_1']*100:.1f}"
            h5 = f"\\textbf{{{s['hit_at_5']*100:.1f}}}" if is_cd else f"{s['hit_at_5']*100:.1f}"
            mrr = f"\\textbf{{{s['mrr_at_5']:.3f}}}" if k == "NaiveDenseRAG" else f"{s['mrr_at_5']:.3f}"
            hub_mark = "" if is_cd else _sig_mark(tq_sig, k, "hub_fp_ratio", False)
            hub = f"\\textbf{{{s['hub_fp_ratio']*100:.1f}}}" if is_cd else f"{s['hub_fp_ratio']*100:.1f}{hub_mark}"
            tm = f"\\textbf{{{t3*100:.1f}}}" if is_cd else f"{t3*100:.1f}"
            lines.append(f"{lbl} & {h1} & {h5} & {mrr} & --- & {hub} & {tm} & {s['abstention_f1']:.3f} & {_fmt_cite_pr(s)} & {_fmt_judge_faith(s)} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\multicolumn{10}{l}{\footnotesize $^{\dagger}$On English MultiHop-RAG, fixed PKM-calibrated refusal threshold ($\tau_{\text{ref}}=0.08$) induces 26.7\% false refusals (and 25.0\% on Standard CRAG); see Section~\ref{sec:res_rq1}.}",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    out_path = paper_dir / "tables" / "table_exp1_main.tex"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    has_e2e = not bool(e1.get("skip_llm", True))
    return True, f"table_exp1_main.tex synced (e2e_populated={has_e2e})"


def sync_table_exp5(results_dir: Path, paper_dir: Path) -> Tuple[bool, str]:
    """Syncs Table 5 Panel A (incremental evolution) and Panel B (Pareto routing if E2E ran)."""
    e5 = _load_json(results_dir / "exp5_efficiency_pareto.json")
    if not e5:
        return False, "exp5_efficiency_pareto.json not found; skipped"

    curve = {int(pt["edit_pct"]): pt for pt in e5.get("incremental_evolution_curve", [])}
    pcts = [p for p in (10, 30, 50) if p in curve] or sorted(curve.keys())[:3]
    cd_t = " / ".join(f"{curve[p]['chronodebias']['elapsed_ms']/1000:.1f}s" for p in pcts)
    cd_e = " / ".join(f"{curve[p]['chronodebias']['embed_calls']:,}" for p in pcts)
    cd_r = " / ".join(f"{curve[p]['chronodebias_chunk_reuse_pct']:.1f}\\%" for p in pcts)
    nd_t = " / ".join(f"{curve[p]['naive_dense']['elapsed_ms']/1000:.1f}s" for p in pcts)
    nd_e = " / ".join(f"{curve[p]['naive_dense']['embed_calls']:,}" for p in pcts)
    gr_t = " / ".join(
        f"{curve[p]['graphrag_lite']['elapsed_ms']/1000:.1f}s" + (r"$^{\dagger}$" if p == pcts[0] and curve[p]["graphrag_lite"]["elapsed_ms"] > 300000 else "")
        for p in pcts
    )
    gr_e = " / ".join(f"{curve[p]['graphrag_lite']['embed_calls']:,}" for p in pcts)
    gr_tok = " / ".join(f"{curve[p]['graphrag_lite']['estimated_tokens']/1000:.1f}K" for p in pcts)

    routing = e5.get("dynamic_routing_and_pareto", {})
    n_q = int(routing.get("n_queries", 480))
    fl_cnt = int(routing.get("llm_tier_distribution", {}).get("flagship", 0))
    fl_rate = float(routing.get("flagship_escalation_rate", 0.0)) * 100.0
    pareto_pts = {p.get("policy", ""): p for p in routing.get("pareto_points", [])}

    def _pareto_row(label: str, key: str, default_route: str, bold: bool = False) -> str:
        pt = pareto_pts.get(key)
        if pt:
            lat = f"{pt.get('p50_latency_ms', 0.0):.0f} ms"
            rt = f"{pt.get('flagship_share', 0.0)*100:.1f}\\%"
            acc = f"{pt.get('overall_acc', 0.0)*100:.1f}\\%"
            if bold:
                return f"\\textbf{{{label}}} & \\textbf{{{lat}}} & N/A & N/A & N/A & \\textbf{{{rt}}} & \\textbf{{{acc}}} \\\\"
            return f"{label} & {lat} & N/A & N/A & N/A & {rt} & {acc} \\\\"
        if bold:
            return f"\\textbf{{{label}}} & \\tbd{{Full A100}} & N/A & N/A & N/A & \\textbf{{{default_route}}} & \\tbd{{Full A100}} \\\\"
        return f"{label} & \\tbd{{Full A100}} & N/A & N/A & N/A & {default_route} & \\tbd{{Full A100}} \\\\"

    lines = [
        "% Auto-synced by scripts/sync_paper_from_results.py",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Incremental update efficiency across corpus edit fractions (10\%--50\% on 192 \bench{} documents using local \texttt{BGE-M3}) and dynamic LLM routing profile (Exp~5). All latency measurements within each panel are strictly scoped to identical hardware and quantization settings.}",
        r"\label{tab:exp5_efficiency}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Regime / Configuration} & \textbf{Update / E2E Latency} & \textbf{Embed Calls} & \textbf{Chunk Reuse} & \textbf{LLM Index Tokens} & \textbf{Flagship Route} & \textbf{Overall Acc} \\",
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{Panel A: Incremental Corpus Evolution Efficiency (10\% / 30\% / 50\% Document Edits, Real BGE-M3)}} \\",
        f"Naive Dense RAG (Doc-Level Re-Index) & {nd_t} & {nd_e} & 0.0\\% & 0 & N/A & --- \\\\",
        f"GraphRAG-Lite (Entity Graph Re-Sync) & {gr_t} & {gr_e} & 0.0\\% & {gr_tok} & N/A & --- \\\\",
        f"\\textbf{{\\sys{{}} (2-Level SHA-256 Sync)}} & \\textbf{{{cd_t}}} & \\textbf{{{cd_e}}} & \\textbf{{{cd_r}}} & \\textbf{{0}} & N/A & --- \\\\",
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{Panel B: Same-GPU Single-Tier vs.\ Conflict-Triggered Dynamic Routing (NVIDIA L4 / A100, Q4\_K\_M)}} \\",
        _pareto_row(r"Static \texttt{qwen3:8b} (Standard Only)", "static_standard", "0.0\\%"),
        _pareto_row(r"Static \texttt{gemma3:12b}", "static_gemma12b", "0.0\\%"),
        _pareto_row(r"Static \texttt{qwen3:14b}", "static_mid", "0.0\\%"),
        _pareto_row(r"Static \texttt{qwen3.8:27b} (Flagship Only)", "static_flagship", "100.0\\%"),
        _pareto_row(r"\sys{} Dynamic Routing (8B/14B $\to$ 27B)", "dynamic_conflict_routing", f"{fl_rate:.1f}\\% ({fl_cnt}/{n_q})", bold=True),
        r"\bottomrule",
        r"\multicolumn{7}{l}{\footnotesize $^{\dagger}$Includes first-pass cold embedding of newly synthesized entity descriptions at 10\% edit; subsequent edits reuse cached entity embeddings.}",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    out_path = paper_dir / "tables" / "table_exp5_efficiency.tex"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True, f"table_exp5_efficiency.tex synced (pareto_points={len(pareto_pts)})"


def sync_table_human(human_agg_json: Optional[Path], paper_dir: Path) -> Tuple[bool, str]:
    """If an aggregated human_eval JSON (or generated table_human_eval.tex) exists, syncs it."""
    if not human_agg_json or not human_agg_json.exists():
        return False, "no human_eval aggregate provided; kept \\tbd{Human Eval} placeholders"
    tex_sibling = human_agg_json.parent / "table_human_eval.tex"
    if tex_sibling.exists():
        (paper_dir / "tables" / "table_human_eval.tex").write_text(
            tex_sibling.read_text(encoding="utf-8"), encoding="utf-8"
        )
        return True, f"copied {tex_sibling} -> paper/tables/table_human_eval.tex"
    return False, "human_eval JSON found without sibling table_human_eval.tex; run benchmarks/human_eval.py aggregate"


def audit_paper_integrity(paper_dir: Path) -> Dict[str, Any]:
    tex_files = sorted(paper_dir.rglob("*.tex"))
    bib_text = (paper_dir / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_text))
    cited = set()
    brace_errs: List[Tuple[str, int, int]] = []
    env_errs: List[Tuple[str, int, int]] = []
    missing_inputs: List[Tuple[str, str]] = []
    missing_figs: List[Tuple[str, str]] = []
    tbd_counts: Dict[str, int] = {}

    for tf in tex_files:
        txt = tf.read_text(encoding="utf-8")
        clean = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in txt.splitlines())
        for m in re.findall(r"\\cite\w*(?:\[[^\]]*\])*\{([^}]+)\}", clean):
            for k in m.split(","):
                if k.strip():
                    cited.add(k.strip())
        if clean.count("{") != clean.count("}"):
            brace_errs.append((str(tf), clean.count("{"), clean.count("}")))
        begins = re.findall(r"\\begin\{([^}]+)\}", clean)
        ends = re.findall(r"\\end\{([^}]+)\}", clean)
        if sorted(begins) != sorted(ends):
            env_errs.append((str(tf), len(begins), len(ends)))
        for inp in re.findall(r"\\input\{([^}]+)\}", clean):
            p = paper_dir / (inp if inp.endswith(".tex") else inp + ".tex")
            if not p.exists():
                missing_inputs.append((str(tf), inp))
        for fig in re.findall(r"\\includegraphics(?:\[[^\]]*\])*\{([^}]+)\}", clean):
            if not (paper_dir / fig).exists():
                missing_figs.append((str(tf), fig))
        for tag in re.findall(r"\\tbd\{([^}]+)\}", clean):
            tbd_counts[tag] = tbd_counts.get(tag, 0) + 1

    report = {
        "tex_files": len(tex_files),
        "bib_entries": len(bib_keys),
        "bib_cited": len(cited),
        "missing_bib": sorted(cited - bib_keys),
        "uncited_bib": sorted(bib_keys - cited),
        "brace_errs": brace_errs,
        "env_errs": env_errs,
        "missing_inputs": missing_inputs,
        "missing_figs": missing_figs,
        "remaining_tbd_tags": tbd_counts,
        "ok": not (cited - bib_keys or brace_errs or env_errs or missing_inputs or missing_figs),
    }
    return report


def pack_overleaf_zip(paper_dir: Path, zip_path: Path) -> Tuple[Path, int, int]:
    """Creates a clean Overleaf-uploadable zip rooted at main.tex (excludes PNG previews & temp files)."""
    skip_suffixes = {".png", ".aux", ".bbl", ".blg", ".log", ".out", ".toc", ".fls", ".fdb_latexmk", ".synctex.gz"}
    count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(paper_dir.rglob("*")):
            if not fp.is_file():
                continue
            if fp.suffix.lower() in skip_suffixes or fp.name == "README_SUBMISSION.md":
                continue
            arcname = fp.relative_to(paper_dir).as_posix()
            zf.write(fp, arcname=arcname)
            count += 1
    return zip_path, count, zip_path.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync paper tables from verified JSONs and build Overleaf zip bundle.")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "data" / "eval" / "paper_results")
    parser.add_argument("--paper-dir", type=Path, default=PROJECT_ROOT / "paper")
    parser.add_argument("--human-agg-json", type=Path, default=None)
    parser.add_argument("--pack-zip", action="store_true", help="Create Overleaf-ready paper_overleaf_bundle.zip")
    parser.add_argument("--zip-out", type=Path, default=PROJECT_ROOT / "paper_overleaf_bundle.zip")
    args = parser.parse_args()

    ok1, msg1 = sync_table_exp1(args.results_dir, args.paper_dir)
    ok5, msg5 = sync_table_exp5(args.results_dir, args.paper_dir)
    okh, msgh = sync_table_human(args.human_agg_json, args.paper_dir)
    print(f"[SYNC] Exp1: {msg1}")
    print(f"[SYNC] Exp5: {msg5}")
    print(f"[SYNC] Human: {msgh}")

    audit = audit_paper_integrity(args.paper_dir)
    print(f"[AUDIT] {json.dumps(audit, ensure_ascii=False)}")
    if not audit["ok"]:
        raise SystemExit("LaTeX/BibTeX integrity audit failed!")

    if args.pack_zip:
        zp, n_files, n_bytes = pack_overleaf_zip(args.paper_dir, args.zip_out)
        print(f"[OVERLEAF_ZIP] {zp} ({n_files} files, {n_bytes/1024:.1f} KB)")


if __name__ == "__main__":
    main()
