"""
Publication-Quality 300-DPI Elsevier Figure Generator for ChronoDebias (IP&M / KBS).

Reads real experiment JSON results from `--input-dir` (default: `data/eval/paper_results`)
and renders crisp 300-DPI PDF + PNG figures into `--output-dir` (default: `paper/figures`):
  1. `fig_exp3_hub_bias.pdf` (+ `.png`):
     2-panel figure: (a) Degree-bucketed Hit@1 & Hub-FPR@5 comparison across target
     backlink degree buckets (1-2, 3-5, 6-10, >10); (b) Hyperparameter sensitivity curve
     for debiasing exponent gamma in [0.0 .. 2.0] trading off Hit@1/Multi-Hop Recall vs Hub-FPR.
  2. `fig_exp4_temporal_robustness.pdf` (+ `.png`):
     Grouped bar chart across Explicit Latest, Implicit Unlabeled, Historical, Diachronic,
     and Implicit Conflict Detection F1 — showing RecencyWeightedRAG's historical collapse
     vs ChronoDebias's balanced performance.
  3. `fig_exp5_efficiency_pareto.pdf` (+ `.png`):
     2-panel figure: (a) Incremental corpus evolution update cost (10%-50% edits) comparing
     ChronoDebias (Two-Level SHA-256) vs NaiveDense vs GraphRAGLite (LightRAG/GraphRAG);
     (b) Latency-Accuracy Pareto frontier (in E2E mode) OR CRAG State & Dynamic Flagship
     Escalation distribution by query category (in retrieval/routing-profile mode — NEVER
     fabricating unmeasured GPU latency numbers!).
  4. `fig_exp6_error_taxonomy.pdf` (+ `.png`):
     Horizontal grouped bar breakdown of automated failure taxonomy across systems.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Colorblind-safe Okabe-Ito / Elsevier academic palette
PALETTE = {
    "ChronoDebias": "#0072B2",        # Deep Academic Blue
    "ChronoDebias_gamma1": "#0072B2",
    "ChronoDebias_gamma0": "#E69F00", # Amber / Orange
    "ChronoDebias_wo_IntentGate": "#E69F00",
    "ChronoDebias_wo_ImplicitDet": "#CC79A7",
    "GraphRAGLite": "#D55E00",        # Vermilion
    "RecencyWeightedRAG": "#CC79A7",  # Reddish Purple
    "StandardCRAG": "#009E73",        # Bluish Green
    "NaiveDenseRAG": "#7F7F7F",       # Neutral Slate Gray
    "BM25PlusReranker": "#56B4E9",    # Sky Blue
}


def _configure_elsevier_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif", "serif"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.35,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> List[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return [str(pdf_path), str(png_path)]


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Figure 1 (Exp 3): Degree-Bucketed Hub Bias & Gamma Sensitivity Curve
# ---------------------------------------------------------------------------

def plot_exp3_hub_bias(exp3: Dict[str, Any], out_dir: Path) -> List[str]:
    _configure_elsevier_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): Degree-Bucketed Hit@1
    buckets = ["1-2", "3-5", "6-10", ">10"]
    cmp_data = exp3.get("degree_bucket_comparison", {})
    methods = [
        ("NaiveDenseRAG", "NaiveDenseRAG"),
        ("GraphRAGLite", "GraphRAGLite (PPR)"),
        ("ChronoDebias_gamma0", "Un-debiased ($\\gamma=0$)"),
        ("ChronoDebias_gamma1", "ChronoDebias ($\\gamma=1.0$)"),
    ]
    present = [(k, lbl) for k, lbl in methods if k in cmp_data]

    x = np.arange(len(buckets))
    width = 0.78 / max(1, len(present))
    for i, (m_key, m_lbl) in enumerate(present):
        vals = [cmp_data[m_key]["degree_buckets"].get(b, {}).get("hit_at_1", 0.0) * 100.0 for b in buckets]
        hub_fpr = cmp_data[m_key].get("overall_hub_fp_ratio", 0.0) * 100.0
        offset = (i - (len(present) - 1) / 2.0) * width
        bars = ax1.bar(
            x + offset,
            vals,
            width=width * 0.92,
            label=f"{m_lbl} (Hub-FPR: {hub_fpr:.1f}%)",
            color=PALETTE.get(m_key, "#333333"),
            edgecolor="white",
            linewidth=0.6,
        )
        for bar, v in zip(bars, vals):
            if v > 0:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 1.2,
                    f"{v:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Deg {b}" for b in buckets])
    ax1.set_ylabel("Hit@1 (%)")
    ax1.set_ylim(0, 114)
    ax1.set_title("(a) Target In-Degree Bucketed Hit@1 & Hub-FPR")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)

    # Panel (b): Gamma Sensitivity Sweep
    sweep = exp3.get("gamma_sweep", [])
    gammas = [pt["gamma"] for pt in sweep]
    hit1_vals = [pt["hit_at_1"] * 100.0 for pt in sweep]
    mh_vals = [pt["multihop_full_recall_at_5"] * 100.0 for pt in sweep]
    fpr_vals = [pt["hub_fp_ratio"] * 100.0 for pt in sweep]

    l1 = ax2.plot(gammas, hit1_vals, marker="o", linewidth=2.0, color="#0072B2", label="Overall Hit@1 (%)")
    l2 = ax2.plot(gammas, mh_vals, marker="s", linewidth=1.8, linestyle="--", color="#009E73", label="Multi-Hop Full Recall@5 (%)")
    ax2.set_xlabel("Degree-Debiasing Exponent $\\gamma$")
    ax2.set_ylabel("Retrieval Accuracy (%)", color="#0072B2")
    ax2.tick_params(axis="y", labelcolor="#0072B2")
    ax2.set_ylim(0, 108)
    ax2.set_xticks(gammas)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.grid(False)
    l3 = ax2_r.plot(gammas, fpr_vals, marker="^", linewidth=2.0, linestyle="-.", color="#D55E00", label="Hub-FPR@5 (%) $\\downarrow$")
    ax2_r.set_ylabel("Hub False-Positive Ratio (%)", color="#D55E00")
    ax2_r.tick_params(axis="y", labelcolor="#D55E00")
    max_fpr = max(fpr_vals) if fpr_vals else 30.0
    ax2_r.set_ylim(0, max(20.0, max_fpr * 1.35))

    ax2.axvline(1.0, color="#444444", linestyle=":", linewidth=1.1, alpha=0.8)
    ax2.text(1.03, 8, "Default $\\gamma=1.0$", fontsize=8.0, color="#333333")
    ax2.set_title("(b) Sensitivity to Debiasing Exponent $\\gamma$")

    lines_all = l1 + l2 + l3
    labels_all = [ln.get_label() for ln in lines_all]
    ax2.legend(lines_all, labels_all, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig_exp3_hub_bias")


# ---------------------------------------------------------------------------
# Figure 2 (Exp 4): Temporal Robustness Across 4 Subsets + Implicit Conflict F1
# ---------------------------------------------------------------------------

def plot_exp4_temporal_robustness(exp4: Dict[str, Any], out_dir: Path) -> List[str]:
    _configure_elsevier_style()
    fig, ax = plt.subplots(figsize=(9.2, 4.2))

    tm = exp4.get("temporal_subset_metrics", {})
    methods = [
        ("NaiveDenseRAG", "NaiveDenseRAG"),
        ("StandardCRAG", "StandardCRAG"),
        ("RecencyWeightedRAG", "RecencyWeightedRAG"),
        ("ChronoDebias_wo_IntentGate", "ChronoDebias (w/o Intent Gate)"),
        ("ChronoDebias", "ChronoDebias (Full)"),
    ]
    present = [(k, lbl) for k, lbl in methods if k in tm]

    metric_specs = [
        ("explicit_latest_acc", "Explicit\nLatest Acc."),
        ("implicit_latest_acc", "Implicit\nLatest Acc."),
        ("historical_acc", "Historical\nQuery Acc."),
        ("diachronic_acc", "Diachronic\nCompare Acc."),
        ("implicit_conflict_f1", "Implicit\nConflict F1"),
    ]

    x = np.arange(len(metric_specs))
    width = 0.80 / max(1, len(present))
    for i, (m_key, m_lbl) in enumerate(present):
        vals = [tm[m_key].get(mk, 0.0) * 100.0 for mk, _ in metric_specs]
        offset = (i - (len(present) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.90,
            label=m_lbl,
            color=PALETTE.get(m_key, "#555555"),
            edgecolor="white",
            linewidth=0.6,
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 1.2,
                f"{v:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metric_specs])
    ax.set_ylabel("Score / Accuracy (%)")
    ax.set_ylim(0, 115)
    ax.set_title("Temporal Evolution Robustness & Zero-Metadata Conflict Detection (Exp 4)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig_exp4_temporal_robustness")


# ---------------------------------------------------------------------------
# Figure 3 (Exp 5): Incremental Update Cost Curve + Pareto / Routing Profile
# ---------------------------------------------------------------------------

def plot_exp5_efficiency_pareto(exp5: Dict[str, Any], out_dir: Path) -> List[str]:
    _configure_elsevier_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))

    # Panel (a): Incremental Update Cost (10% - 50% edits)
    curve = exp5.get("incremental_evolution_curve", [])
    pcts = [pt["edit_pct"] for pt in curve]
    cd_emb = [pt["chronodebias"]["embed_calls"] for pt in curve]
    nd_emb = [pt["naive_dense"]["embed_calls"] for pt in curve]
    gr_ops = [pt["graphrag_lite"]["embed_calls"] + pt["graphrag_lite"]["llm_calls"] for pt in curve]
    cd_ms = [pt["chronodebias"]["elapsed_ms"] for pt in curve]
    gr_ms = [pt["graphrag_lite"]["elapsed_ms"] for pt in curve]

    ax1.plot(pcts, cd_emb, marker="o", linewidth=2.2, color="#0072B2", label="ChronoDebias (SHA-256 Emb, 0 LLM)")
    ax1.plot(pcts, nd_emb, marker="s", linewidth=1.8, linestyle="--", color="#7F7F7F", label="NaiveDense (Doc-Level Emb, 0 LLM)")
    ax1.plot(pcts, gr_ops, marker="^", linewidth=2.2, linestyle="-.", color="#D55E00", label="GraphRAGLite (Emb + LLM Extract/Merge)")
    ax1.set_xlabel("Incremental Corpus Edit Fraction (%)")
    ax1.set_ylabel("Total Model API Calls (Emb + LLM)")
    ax1.set_xticks(pcts)
    ax1.set_title("(a) Incremental Sync Cost vs. Corpus Edit Rate")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9)

    if curve:
        last_reuse = curve[-1].get("chronodebias_chunk_reuse_pct", 0.0)
        last_toks = curve[-1]["graphrag_lite"].get("estimated_tokens", 0)
        ax1.annotate(
            f"ChronoDebias reuse: {last_reuse:.0f}%\nGraphRAGLite@50%: {last_toks:,} LLM tok",
            xy=(pcts[-1], cd_emb[-1]),
            xytext=(pcts[max(0, len(pcts) // 2 - 1)], max(gr_ops) * 0.45 if gr_ops else 10),
            fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.3", fc="#F7F9FC", ec="#0072B2", lw=0.8),
        )

    # Panel (b): Live E2E Pareto Frontier if measured, otherwise real CRAG State / Dynamic Escalation Breakdown
    rp = exp5.get("dynamic_routing_and_pareto", {})
    pareto_pts = rp.get("pareto_points", [])

    if pareto_pts:
        for pt in pareto_pts:
            lat = pt["avg_latency_ms"]
            acc = pt.get("answer_kw_recall", 0.0) * 100.0
            is_dyn = pt["strategy"].startswith("Dynamic")
            color = "#0072B2" if is_dyn else "#D55E00"
            marker = "*" if is_dyn else "o"
            ms = 12 if is_dyn else 7
            ax2.scatter([lat], [acc], s=ms ** 2, color=color, marker=marker, zorder=5)
            ax2.annotate(
                f"{pt['strategy']}\n(Flagship {pt['flagship_ratio']*100:.0f}%)",
                (lat, acc),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=7.6,
            )
        ax2.set_xlabel("Average E2E Latency (ms)")
        ax2.set_ylabel("Answer Factual Recall (%)")
        ax2.set_title("(b) Dynamic Conflict-Triggered Routing Pareto Frontier")
    else:
        # Honest visualization of real measured CRAG State & Dynamic Escalation distribution
        by_cat = rp.get("by_category_crag_states", {})
        cats = sorted(by_cat.keys())
        states = ["HIGH_CONF_DIRECT", "CONFLICT_ARBITRATION", "LOW_CONF_REWRITE", "REFUSED_UNANSWERABLE"]
        st_colors = {
            "HIGH_CONF_DIRECT": "#009E73",
            "CONFLICT_ARBITRATION": "#D55E00",
            "LOW_CONF_REWRITE": "#E69F00",
            "REFUSED_UNANSWERABLE": "#0072B2",
        }
        st_labels = {
            "HIGH_CONF_DIRECT": "Direct (Standard LLM)",
            "CONFLICT_ARBITRATION": "Conflict -> Flagship LLM",
            "LOW_CONF_REWRITE": "CRAG Rewrite",
            "REFUSED_UNANSWERABLE": "Refused (0 Gen Cost)",
        }
        y = np.arange(len(cats))
        left = np.zeros(len(cats), dtype=np.float64)
        for st in states:
            vals = np.array([
                100.0 * by_cat[c].get(st, 0) / max(1, sum(by_cat[c].values())) for c in cats
            ])
            ax2.barh(y, vals, left=left, label=st_labels[st], color=st_colors[st], edgecolor="white", height=0.62)
            left += vals
        ax2.set_yticks(y)
        ax2.set_yticklabels([c.replace("_", " ") for c in cats], fontsize=7.8)
        ax2.set_xlabel("Query Routing Share (%)")
        ax2.set_xlim(0, 102)
        esc_pct = rp.get("flagship_escalation_rate", 0.0) * 100.0
        ax2.set_title(f"(b) Conflict-Triggered Routing Share (Flagship: {esc_pct:.1f}%)")
        ax2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.15), ncol=2, frameon=False, fontsize=7.6)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig_exp5_efficiency_pareto")


# ---------------------------------------------------------------------------
# Figure 4 (Exp 6): Failure Analysis Taxonomy Breakdown
# ---------------------------------------------------------------------------

def plot_exp6_error_taxonomy(exp6: Dict[str, Any], out_dir: Path) -> List[str]:
    _configure_elsevier_style()
    fig, ax = plt.subplots(figsize=(9.0, 4.3))

    tax = exp6.get("taxonomy_by_system", {})
    systems = [s for s in ("NaiveDenseRAG", "RecencyWeightedRAG", "GraphRAGLite", "ChronoDebias") if s in tax]
    if not systems:
        plt.close(fig)
        return []

    categories = list(next(iter(tax.values()))["counts"].keys())
    y = np.arange(len(categories))
    height = 0.80 / max(1, len(systems))

    for i, s_name in enumerate(systems):
        vals = [tax[s_name]["counts"].get(c, 0) for c in categories]
        offset = (i - (len(systems) - 1) / 2.0) * height
        bars = ax.barh(
            y + offset,
            vals,
            height=height * 0.90,
            label=f"{s_name} (Failed: {tax[s_name]['failed_queries']})",
            color=PALETTE.get(s_name, "#555555"),
            edgecolor="white",
            linewidth=0.6,
        )
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(v + 0.3, bar.get_y() + bar.get_height() / 2.0, str(v), va="center", ha="left", fontsize=7.4)

    ax.set_yticks(y)
    ax.set_yticklabels(categories)
    ax.invert_yaxis()
    ax.set_xlabel("Error Occurrence Count (Lower is Better)")
    ax.set_title("Automated Failure Taxonomy Comparison Across Systems (Exp 6)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig_exp6_error_taxonomy")


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 300-DPI Elsevier PDF+PNG Figures from Experiment JSONs")
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "data" / "eval" / "paper_results")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "paper" / "figures")
    args = parser.parse_args()

    in_dir = args.input_dir.resolve()
    out_dir = args.output_dir.resolve()
    generated: List[str] = []

    exp3 = _load_json(in_dir / "exp3_hub_bias.json")
    if exp3:
        generated.extend(plot_exp3_hub_bias(exp3, out_dir))

    exp4 = _load_json(in_dir / "exp4_temporal_robustness.json")
    if exp4:
        generated.extend(plot_exp4_temporal_robustness(exp4, out_dir))

    exp5 = _load_json(in_dir / "exp5_efficiency_pareto.json")
    if exp5:
        generated.extend(plot_exp5_efficiency_pareto(exp5, out_dir))

    exp6 = _load_json(in_dir / "exp6_error_taxonomy.json")
    if exp6:
        generated.extend(plot_exp6_error_taxonomy(exp6, out_dir))

    if not generated:
        print(f"[WARN] No experiment JSONs found in {in_dir}. Run scripts/run_paper_experiments.py first.")
    else:
        print(f"=== Generated {len(generated)} publication figure files in {out_dir} ===")
        for p in generated:
            print(f"  - {p}")


if __name__ == "__main__":
    main()
