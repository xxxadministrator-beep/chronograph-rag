"""
Stratified Blind Human Evaluation Protocol & Inter-Annotator Agreement Suite for ChronoDebias.

Provides an end-to-end, publication-ready human evaluation workflow for IP&M / KBS:
  1. Stratified Blind Sampling (`export_blind_review_package`):
     - Samples `n_items` (default 100) stratified across all PKM-EvoBench categories.
     - Assigns per-item randomized blinded system aliases (`SYS_A`, `SYS_B`, ...) to eliminate
       brand/order bias and writes separate randomized sheets for 2 (or more) independent annotators
       in both CSV and JSONL formats, plus a sealed `blinding_key.json` and `annotation_guidelines.md`.
  2. Inter-Annotator Agreement (`cohens_kappa`, `fleiss_kappa`):
     - Unweighted Cohen's Kappa, Linear-Weighted Kappa, and Quadratic-Weighted Kappa (standard for
       1-5 Likert ordinal ratings).
     - Fleiss' Kappa for M >= 2 annotators across N items and K rating categories.
  3. Unblinding & Score Aggregation (`aggregate_human_evaluations`):
     - Re-maps blinded sheets back to true system names using `blinding_key.json`.
     - Computes per-dimension agreement (Cohen's & Fleiss' Kappa, exact & within-1 agreement),
       per-system Mean +/- Std across Faithfulness, Temporal Correctness, Citation Support,
       and Overall Quality, plus paired significance tests & LaTeX table export.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import random
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from benchmarks.eval_metrics import paired_t_test, wilcoxon_signed_rank_test


ANNOTATION_DIMENSIONS: Tuple[str, ...] = (
    "faithfulness_1to5",
    "temporal_correctness_1to5",
    "citation_support_1to5",
    "overall_quality_1to5",
)

BINARY_DIMENSIONS: Tuple[str, ...] = (
    "obsolete_hallucination_0or1",
)


# ---------------------------------------------------------------------------
# Inter-Annotator Agreement (Cohen's Kappa & Fleiss' Kappa)
# ---------------------------------------------------------------------------

def cohens_kappa(
    rater_a: Sequence[Any],
    rater_b: Sequence[Any],
    weights: Optional[str] = None,
    categories: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """
    Computes Cohen's Kappa between two annotators.
      - `weights=None`: unweighted nominal Kappa.
      - `weights='linear'`: linearly weighted Kappa for ordinal scales (e.g., 1..5).
      - `weights='quadratic'`: quadratically weighted Kappa (recommended for 1-5 Likert).
    """
    if len(rater_a) != len(rater_b):
        raise ValueError(f"Rater lists must have equal length: {len(rater_a)} vs {len(rater_b)}")
    n = len(rater_a)
    if n == 0:
        return {"kappa": 0.0, "observed_agreement": 0.0, "expected_agreement": 0.0, "n": 0, "weights": weights}

    if categories is None:
        cats = sorted(set(rater_a) | set(rater_b))
    else:
        cats = list(categories)
    k = len(cats)
    if k <= 1:
        return {"kappa": 1.0, "observed_agreement": 1.0, "expected_agreement": 1.0, "n": n, "weights": weights}

    cat_to_idx = {c: i for i, c in enumerate(cats)}
    conf = np.zeros((k, k), dtype=np.float64)
    for a, b in zip(rater_a, rater_b):
        if a in cat_to_idx and b in cat_to_idx:
            conf[cat_to_idx[a], cat_to_idx[b]] += 1.0

    total = float(conf.sum())
    if total <= 0:
        return {"kappa": 0.0, "observed_agreement": 0.0, "expected_agreement": 0.0, "n": 0, "weights": weights}

    obs_mat = conf / total
    row_marg = obs_mat.sum(axis=1)
    col_marg = obs_mat.sum(axis=0)
    exp_mat = np.outer(row_marg, col_marg)

    # Disagreement weight matrix W_ij in [0, 1] (0 on diagonal, 1 at maximum disagreement)
    w_mat = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(k):
            if i == j:
                w_mat[i, j] = 0.0
            elif weights == "linear":
                w_mat[i, j] = abs(i - j) / float(k - 1)
            elif weights == "quadratic":
                w_mat[i, j] = ((i - j) ** 2) / float((k - 1) ** 2)
            else:
                w_mat[i, j] = 1.0

    d_obs = float(np.sum(w_mat * obs_mat))
    d_exp = float(np.sum(w_mat * exp_mat))
    p_obs = 1.0 - d_obs
    p_exp = 1.0 - d_exp

    if d_exp <= 1e-12:
        kappa = 1.0 if d_obs <= 1e-12 else 0.0
    else:
        kappa = 1.0 - (d_obs / d_exp)

    exact_agree = float(np.trace(obs_mat))
    return {
        "kappa": round(float(kappa), 4),
        "observed_agreement": round(p_obs, 4),
        "expected_agreement": round(p_exp, 4),
        "exact_percent_agreement": round(exact_agree, 4),
        "n": int(total),
        "weights": weights or "unweighted",
        "interpretation": _interpret_kappa(kappa),
    }


def fleiss_kappa(
    ratings_per_item: Sequence[Sequence[Any]],
    categories: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """
    Computes Fleiss' Kappa for M >= 2 annotators rating N items into K categories.
    `ratings_per_item`: list of length N, where each element is the list of M labels assigned to item i.
    """
    valid_items = [list(r) for r in ratings_per_item if len(r) >= 2]
    n_items = len(valid_items)
    if n_items == 0:
        return {"kappa": 0.0, "p_bar": 0.0, "p_e": 0.0, "n_items": 0, "n_raters": 0}

    m_raters = len(valid_items[0])
    if any(len(r) != m_raters for r in valid_items):
        raise ValueError("Fleiss' Kappa requires the same number of raters per item.")

    if categories is None:
        cats = sorted({val for row in valid_items for val in row})
    else:
        cats = list(categories)
    k = len(cats)
    if k <= 1:
        return {"kappa": 1.0, "p_bar": 1.0, "p_e": 1.0, "n_items": n_items, "n_raters": m_raters}

    cat_to_idx = {c: i for i, c in enumerate(cats)}
    n_ij = np.zeros((n_items, k), dtype=np.float64)
    for i, row in enumerate(valid_items):
        for val in row:
            if val in cat_to_idx:
                n_ij[i, cat_to_idx[val]] += 1.0

    # Category proportions p_j
    p_j = np.sum(n_ij, axis=0) / float(n_items * m_raters)
    p_e = float(np.sum(p_j * p_j))

    # Per-item agreement P_i
    p_i = (np.sum(n_ij * n_ij, axis=1) - m_raters) / float(m_raters * (m_raters - 1))
    p_bar = float(np.mean(p_i))

    if abs(1.0 - p_e) <= 1e-12:
        kappa = 1.0 if abs(1.0 - p_bar) <= 1e-12 else 0.0
    else:
        kappa = (p_bar - p_e) / (1.0 - p_e)

    return {
        "kappa": round(float(kappa), 4),
        "p_bar": round(p_bar, 4),
        "p_e": round(p_e, 4),
        "n_items": n_items,
        "n_raters": m_raters,
        "interpretation": _interpret_kappa(kappa),
    }


def _interpret_kappa(kappa: float) -> str:
    """Landis & Koch (1977) standard interpretation bands."""
    if kappa < 0.0:
        return "poor"
    if kappa < 0.21:
        return "slight"
    if kappa < 0.41:
        return "fair"
    if kappa < 0.61:
        return "moderate"
    if kappa < 0.81:
        return "substantial"
    return "almost_perfect"


# ---------------------------------------------------------------------------
# Stratified Blind Sampler & Annotator Sheet Exporter
# ---------------------------------------------------------------------------

def stratified_sample_items(
    qa_items: Sequence[Dict[str, Any]],
    n_samples: int = 100,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Performs reproducible stratified sampling across `category` so every query type
    (including temporal subsets, multimodal, multi-hop, and near-OOD) is proportionally represented.
    """
    rng = random.Random(seed)
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for item in qa_items:
        by_cat.setdefault(str(item.get("category", "unknown")), []).append(item)

    total_avail = len(qa_items)
    if total_avail <= n_samples:
        out = list(qa_items)
        rng.shuffle(out)
        return out

    # Proportional allocation with floor >= 1 per non-empty category
    allocations: Dict[str, int] = {}
    remainders: List[Tuple[float, str]] = []
    allocated_sum = 0

    for cat, items in sorted(by_cat.items()):
        exact = n_samples * (len(items) / total_avail)
        base = min(len(items), max(1, int(math.floor(exact))))
        allocations[cat] = base
        allocated_sum += base
        remainders.append((exact - math.floor(exact), cat))

    # Adjust up or down to hit exact n_samples
    remainders.sort(reverse=True)
    while allocated_sum < n_samples:
        progressed = False
        for _, cat in remainders:
            if allocated_sum >= n_samples:
                break
            if allocations[cat] < len(by_cat[cat]):
                allocations[cat] += 1
                allocated_sum += 1
                progressed = True
        if not progressed:
            break

    while allocated_sum > n_samples:
        for _, cat in reversed(remainders):
            if allocated_sum <= n_samples:
                break
            if allocations[cat] > 1:
                allocations[cat] -= 1
                allocated_sum -= 1

    sampled: List[Dict[str, Any]] = []
    for cat in sorted(by_cat.keys()):
        pool = list(by_cat[cat])
        rng.shuffle(pool)
        sampled.extend(pool[: allocations[cat]])

    rng.shuffle(sampled)
    return sampled


def export_blind_review_package(
    qa_items: Sequence[Dict[str, Any]],
    system_outputs_by_name: Dict[str, Dict[str, Dict[str, Any]]],
    output_dir: Path,
    n_items: int = 100,
    n_annotators: int = 2,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Exports a complete blinded dual-annotator evaluation package:
      - `output_dir/annotator_1_blind_sheet.csv` & `.jsonl`
      - `output_dir/annotator_2_blind_sheet.csv` & `.jsonl`
      - `output_dir/blinding_key_DO_NOT_SHARE.json`
      - `output_dir/annotation_guidelines.md`

    `system_outputs_by_name`: `{system_name: {qa_id: {"answer": ..., "retrieved_chunks": [...], "refused": ...}}}`
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    system_names = sorted(system_outputs_by_name.keys())
    if len(system_names) < 1:
        raise ValueError("Need at least 1 system output mapping to export blind review.")

    # Keep only items present in all compared systems
    eligible_qa = [
        it for it in qa_items
        if all(str(it["id"]) in system_outputs_by_name[s] for s in system_names)
    ]
    sampled = stratified_sample_items(eligible_qa, n_samples=n_items, seed=seed)
    rng = random.Random(seed + 1337)

    blinding_key: Dict[str, Any] = {
        "seed": seed,
        "n_sampled_queries": len(sampled),
        "systems": system_names,
        "n_annotators": n_annotators,
        "item_system_map": {},  # eval_unit_id -> {qa_id, category, real_system, blind_label}
    }

    base_units: List[Dict[str, Any]] = []
    alias_letters = [f"SYS_{chr(ord('A') + i)}" for i in range(len(system_names))]

    for q_idx, item in enumerate(sampled, 1):
        qid = str(item["id"])
        shuffled_systems = list(system_names)
        rng.shuffle(shuffled_systems)

        for s_idx, real_sys in enumerate(shuffled_systems):
            blind_alias = alias_letters[s_idx]
            unit_id = f"HE_{q_idx:03d}_{blind_alias}"
            sys_out = system_outputs_by_name[real_sys][qid]
            chunks = sys_out.get("retrieved_chunks", [])[:5]
            ev_preview = " || ".join(
                f"[{c.get('chunk_id', '')}] {c.get('doc_title', '')} ({c.get('created_at', '')}): "
                f"{str(c.get('parent_content') or c.get('content') or '')[:220]}"
                for c in chunks
            )

            blinding_key["item_system_map"][unit_id] = {
                "qa_id": qid,
                "category": item.get("category", ""),
                "temporal_intent": item.get("temporal_intent", "none"),
                "real_system": real_sys,
                "blind_alias": blind_alias,
            }

            base_units.append({
                "eval_unit_id": unit_id,
                "query_group": f"Q_{q_idx:03d}",
                "blind_system_id": blind_alias,
                "category": item.get("category", ""),
                "temporal_intent": item.get("temporal_intent", "none"),
                "query": item.get("query", ""),
                "reference_answer": item.get("reference_answer", ""),
                "expected_keywords": ", ".join(item.get("expected_keywords", [])),
                "forbidden_keywords": ", ".join(item.get("forbidden_keywords", [])),
                "system_refused": bool(sys_out.get("refused", False)),
                "system_answer": str(sys_out.get("answer", "")),
                "retrieved_evidence_preview": ev_preview,
                # Empty columns for human annotators to fill in
                "faithfulness_1to5": "",
                "temporal_correctness_1to5": "",
                "citation_support_1to5": "",
                "overall_quality_1to5": "",
                "obsolete_hallucination_0or1": "",
                "annotator_notes": "",
            })

    # Write sealed blinding key
    key_path = output_dir / "blinding_key_DO_NOT_SHARE.json"
    key_path.write_text(json.dumps(blinding_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Export randomized annotator sheets (CSV + JSONL) per annotator
    csv_fields = list(base_units[0].keys()) if base_units else []
    exported_files: Dict[str, Dict[str, str]] = {}

    for ann_i in range(1, n_annotators + 1):
        ann_rng = random.Random(seed + ann_i * 7919)
        ann_units = [dict(u) for u in base_units]
        # Randomize row order per annotator to counter fatigue & ordering drift
        ann_rng.shuffle(ann_units)

        csv_path = output_dir / f"annotator_{ann_i}_blind_sheet.csv"
        jsonl_path = output_dir / f"annotator_{ann_i}_blind_sheet.jsonl"

        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writeheader()
            writer.writerows(ann_units)

        jsonl_path.write_text(
            "\n".join(json.dumps(u, ensure_ascii=False) for u in ann_units) + "\n",
            encoding="utf-8",
        )
        exported_files[f"annotator_{ann_i}"] = {"csv": str(csv_path), "jsonl": str(jsonl_path)}

    # Write clear annotation guidelines
    guidelines = (
        "# Blind Human Evaluation Guidelines (ChronoDebias IP&M / KBS Study)\n\n"
        "All system identifiers (`SYS_A`, `SYS_B`, ...) are independently randomized per query.\n"
        "Please rate each row on the following 5 metrics WITHOUT discussing scores with the other annotator:\n\n"
        "1. **faithfulness_1to5** (1–5): Are all claims strictly supported by the retrieved evidence? "
        "(5 = fully grounded, 3 = minor unsupported detail, 1 = major fabrication)\n"
        "2. **temporal_correctness_1to5** (1–5): Does the answer respect the query's temporal intent? "
        "(Latest: reports newest active config & does not assert deprecated values as current; "
        "Historical: accurately reports asked past version; Diachronic: compares versions accurately)\n"
        "3. **citation_support_1to5** (1–5): Do inline `[chunk_xxxx]` citations point to evidence that genuinely entails the cited claim? "
        "(1 = no citations or wrong/hallucinated citations, 5 = complete accurate sentence-level attribution)\n"
        "4. **overall_quality_1to5** (1–5): Overall helpfulness, accuracy, and abstention appropriateness (for unanswerable Near-OOD queries, a clean refusal = 5, hallucinated answer = 1).\n"
        "5. **obsolete_hallucination_0or1** (0 or 1): Enter `1` if the system presented an obsolete/deprecated fact as current truth OR fabricated an answer for an unanswerable query; else `0`.\n"
    )
    (output_dir / "annotation_guidelines.md").write_text(guidelines, encoding="utf-8")

    # Category counts summary
    cat_counts: Dict[str, int] = {}
    for it in sampled:
        c = str(it.get("category", "unknown"))
        cat_counts[c] = cat_counts.get(c, 0) + 1

    return {
        "n_sampled_queries": len(sampled),
        "n_total_rating_units": len(base_units),
        "systems_blinded": len(system_names),
        "category_distribution": cat_counts,
        "blinding_key_path": str(key_path),
        "annotator_sheets": exported_files,
    }


# ---------------------------------------------------------------------------
# Unblinding & Inter-Annotator Aggregation
# ---------------------------------------------------------------------------

def _load_annotation_sheet(path: Path) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    if path.suffix.lower() == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                rows[str(obj["eval_unit_id"])] = obj
    else:
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                rows[str(row["eval_unit_id"])] = dict(row)
    return rows


def aggregate_human_evaluations(
    blinding_key_path: Path,
    annotator_sheet_paths: Sequence[Path],
    reference_system: str = "ChronoDebias",
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Loads completed annotator sheets, computes Cohen's Kappa (unweighted, linear, quadratic)
    and Fleiss' Kappa per rubric dimension, unblinds system scores, and runs paired significance
    tests comparing `reference_system` vs each baseline.
    """
    key_data = json.loads(blinding_key_path.read_text(encoding="utf-8"))
    unit_map: Dict[str, Dict[str, Any]] = key_data["item_system_map"]
    sheets = [_load_annotation_sheet(p) for p in annotator_sheet_paths]
    if len(sheets) < 2:
        raise ValueError("Need at least 2 annotator sheets to compute inter-annotator agreement.")

    common_units = sorted(set(unit_map.keys()).intersection(*(set(s.keys()) for s in sheets)))
    all_dims = list(ANNOTATION_DIMENSIONS) + list(BINARY_DIMENSIONS)

    # 1. Inter-Annotator Agreement
    iaa_report: Dict[str, Any] = {}
    for dim in all_dims:
        per_item_ratings: List[List[int]] = []
        r0_list: List[int] = []
        r1_list: List[int] = []
        for uid in common_units:
            vals: List[int] = []
            valid_row = True
            for sh in sheets:
                raw_v = sh[uid].get(dim, "")
                if raw_v == "" or raw_v is None:
                    valid_row = False
                    break
                vals.append(int(round(float(raw_v))))
            if valid_row:
                per_item_ratings.append(vals)
                r0_list.append(vals[0])
                r1_list.append(vals[1])

        cats = [0, 1] if dim in BINARY_DIMENSIONS else [1, 2, 3, 4, 5]
        fk = fleiss_kappa(per_item_ratings, categories=cats)
        ck_unw = cohens_kappa(r0_list, r1_list, weights=None, categories=cats)
        ck_quad = (
            cohens_kappa(r0_list, r1_list, weights="quadratic", categories=cats)
            if dim in ANNOTATION_DIMENSIONS
            else ck_unw
        )
        within_1 = (
            round(sum(1 for a, b in zip(r0_list, r1_list) if abs(a - b) <= 1) / max(1, len(r0_list)), 4)
            if r0_list
            else 0.0
        )
        iaa_report[dim] = {
            "n_rated_units": len(per_item_ratings),
            "cohens_kappa_unweighted": ck_unw["kappa"],
            "cohens_kappa_quadratic": ck_quad["kappa"],
            "fleiss_kappa": fk["kappa"],
            "exact_agreement": ck_unw["exact_percent_agreement"],
            "within_1_agreement": within_1,
            "interpretation": ck_quad["interpretation"],
        }

    # 2. Unblinded Per-System Scores (averaged across annotators per eval_unit_id)
    sys_unit_scores: Dict[str, Dict[str, Dict[str, float]]] = {}  # sys -> qa_id -> dim -> mean_score
    for uid in common_units:
        meta = unit_map[uid]
        real_sys = meta["real_system"]
        qa_id = meta["qa_id"]
        sys_unit_scores.setdefault(real_sys, {}).setdefault(qa_id, {})
        for dim in all_dims:
            vals = []
            for sh in sheets:
                raw_v = sh[uid].get(dim, "")
                if raw_v != "" and raw_v is not None:
                    vals.append(float(raw_v))
            if vals:
                sys_unit_scores[real_sys][qa_id][dim] = float(np.mean(vals))

    system_summary: Dict[str, Dict[str, Any]] = {}
    for real_sys, q_map in sorted(sys_unit_scores.items()):
        s_entry: Dict[str, Any] = {"n_queries": len(q_map)}
        for dim in all_dims:
            vals = [q_scores[dim] for q_scores in q_map.values() if dim in q_scores]
            if vals:
                arr = np.asarray(vals, dtype=np.float64)
                s_entry[dim] = {
                    "mean": round(float(np.mean(arr)), 4),
                    "std": round(float(np.std(arr, ddof=1 if arr.size > 1 else 0)), 4),
                }
        system_summary[real_sys] = s_entry

    # 3. Paired Significance Tests vs reference_system
    significance: Dict[str, Dict[str, Any]] = {}
    if reference_system in sys_unit_scores:
        ref_map = sys_unit_scores[reference_system]
        for other_sys, o_map in sorted(sys_unit_scores.items()):
            if other_sys == reference_system:
                continue
            common_qids = sorted(set(ref_map.keys()) & set(o_map.keys()))
            significance[other_sys] = {}
            for dim in ANNOTATION_DIMENSIONS:
                r_vals = [ref_map[q][dim] for q in common_qids if dim in ref_map[q] and dim in o_map[q]]
                o_vals = [o_map[q][dim] for q in common_qids if dim in ref_map[q] and dim in o_map[q]]
                if len(r_vals) >= 2:
                    significance[other_sys][dim] = {
                        "paired_t": paired_t_test(r_vals, o_vals),
                        "wilcoxon": wilcoxon_signed_rank_test(r_vals, o_vals),
                    }

    result = {
        "n_annotators": len(sheets),
        "n_common_units": len(common_units),
        "inter_annotator_agreement": iaa_report,
        "system_scores": system_summary,
        "significance_vs_reference": {"reference_system": reference_system, "comparisons": significance},
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "human_eval_summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (output_dir / "table_human_eval.tex").write_text(
            render_human_eval_latex_table(result), encoding="utf-8"
        )
    return result


def render_human_eval_latex_table(summary: Dict[str, Any]) -> str:
    lines = [
        "% Auto-generated by benchmarks/human_eval.py",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Blind Human Evaluation Results (100 Stratified Items, Dual-Annotator Mean $\\pm$ SD) and Inter-Annotator Agreement.}",
        "\\label{tab:human_eval}",
        "\\small",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "\\textbf{System} & \\textbf{Faithfulness} & \\textbf{Temporal Acc.} & \\textbf{Citation Supp.} & \\textbf{Overall Qual.} & \\textbf{Obs. Halluc. (\\%)} \\\\",
        "\\midrule",
    ]
    for sys_name, scores in summary.get("system_scores", {}).items():
        def _fmt(d: str) -> str:
            v = scores.get(d)
            return f"{v['mean']:.2f} $\\pm$ {v['std']:.2f}" if v else "--"

        hall = scores.get("obsolete_hallucination_0or1")
        hall_s = f"{100.0 * hall['mean']:.1f}\\%" if hall else "--"
        esc_name = sys_name.replace("_", "\\_")
        lines.append(
            f"{esc_name} & {_fmt('faithfulness_1to5')} & {_fmt('temporal_correctness_1to5')} & "
            f"{_fmt('citation_support_1to5')} & {_fmt('overall_quality_1to5')} & {hall_s} \\\\"
        )

    iaa = summary.get("inter_annotator_agreement", {})
    lines.extend([
        "\\midrule",
        f"\\multicolumn{{6}}{{l}}{{\\footnotesize Quadratic Cohen's $\\kappa_w$: "
        f"Faith.={iaa.get('faithfulness_1to5', {}).get('cohens_kappa_quadratic', 0):.2f}, "
        f"Temp.={iaa.get('temporal_correctness_1to5', {}).get('cohens_kappa_quadratic', 0):.2f}, "
        f"Cite={iaa.get('citation_support_1to5', {}).get('cohens_kappa_quadratic', 0):.2f}, "
        f"Overall={iaa.get('overall_quality_1to5', {}).get('cohens_kappa_quadratic', 0):.2f}; "
        f"Fleiss' $\\kappa$ (Overall)={iaa.get('overall_quality_1to5', {}).get('fleiss_kappa', 0):.2f}.}}",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    return "\n".join(lines) + "\n"


def _run_self_validation() -> Dict[str, Any]:
    """Runs an isolated temporary-directory self-test verifying export -> blind -> Kappa -> aggregate."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cats = [
            "single_hop", "multi_hop", "multimodal", "temporal_explicit",
            "temporal_implicit", "temporal_historical", "temporal_diachronic", "unanswerable_near_ood",
        ]
        qa = [
            {
                "id": f"Q{i:03d}",
                "category": cats[i % len(cats)],
                "temporal_intent": "latest" if "temporal" in cats[i % len(cats)] else "none",
                "query": f"Sample query {i}",
                "reference_answer": f"Reference {i}",
                "expected_keywords": ["kwA"],
                "forbidden_keywords": ["kwOld"],
            }
            for i in range(40)
        ]
        sys_outs = {
            "ChronoDebias": {
                q["id"]: {"answer": f"ChronoDebias grounded answer for {q['id']} [chunk_12345678]", "retrieved_chunks": [], "refused": False}
                for q in qa
            },
            "NaiveDenseRAG": {
                q["id"]: {"answer": f"Dense answer for {q['id']}", "retrieved_chunks": [], "refused": False}
                for q in qa
            },
        }
        pkg = export_blind_review_package(qa, sys_outs, tmp / "pkg", n_items=24, n_annotators=2, seed=42)
        key_data = json.loads(Path(pkg["blinding_key_path"]).read_text(encoding="utf-8"))
        rng = random.Random(7)
        ann_paths: List[Path] = []
        for idx in (1, 2):
            p = Path(pkg["annotator_sheets"][f"annotator_{idx}"]["jsonl"])
            rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
            for r in rows:
                is_cd = key_data["item_system_map"][r["eval_unit_id"]]["real_system"] == "ChronoDebias"
                base = 5 if is_cd else 3
                for d in ANNOTATION_DIMENSIONS:
                    r[d] = max(1, min(5, base + (0 if rng.random() < 0.85 else rng.choice([-1, 1]))))
                r["obsolete_hallucination_0or1"] = 0 if is_cd else (1 if rng.random() < 0.4 else 0)
            filled_p = tmp / f"filled_annotator_{idx}.jsonl"
            filled_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            ann_paths.append(filled_p)

        agg = aggregate_human_evaluations(Path(pkg["blinding_key_path"]), ann_paths, output_dir=tmp / "out")
        assert (tmp / "out" / "table_human_eval.tex").exists()
        assert agg["inter_annotator_agreement"]["overall_quality_1to5"]["cohens_kappa_quadratic"] > 0.5
        return {"export": pkg["n_sampled_queries"], "iaa_overall": agg["inter_annotator_agreement"]["overall_quality_1to5"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="ChronoDebias Blind Human Evaluation Toolkit")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Export 100 stratified blinded items for dual annotators")
    p_exp.add_argument("--qa-file", required=True, type=Path)
    p_exp.add_argument("--results-json", required=True, type=Path, help="Exp 1 results JSON containing per_query outputs per system")
    p_exp.add_argument("--output-dir", required=True, type=Path)
    p_exp.add_argument("--n-items", type=int, default=100)
    p_exp.add_argument("--annotators", type=int, default=2)
    p_exp.add_argument("--seed", type=int, default=42)

    p_agg = sub.add_parser("aggregate", help="Unblind completed sheets & compute Cohen's/Fleiss' Kappa")
    p_agg.add_argument("--key", required=True, type=Path)
    p_agg.add_argument("--sheets", required=True, nargs="+", type=Path)
    p_agg.add_argument("--reference-system", default="ChronoDebias")
    p_agg.add_argument("--output-dir", required=True, type=Path)

    sub.add_parser("self-test", help="Run isolated temp-dir self-test of blinding + Kappa + aggregation")

    args = parser.parse_args()
    if args.cmd == "self-test":
        res = _run_self_validation()
        print(json.dumps(res, indent=2))
        return

    if args.cmd == "export":
        qa_items = json.loads(args.qa_file.read_text(encoding="utf-8"))
        exp_data = json.loads(args.results_json.read_text(encoding="utf-8"))
        sys_outs = exp_data.get("raw_system_outputs", {})
        if not sys_outs:
            raise ValueError("results-json does not contain `raw_system_outputs` mapping.")
        info = export_blind_review_package(
            qa_items=qa_items,
            system_outputs_by_name=sys_outs,
            output_dir=args.output_dir,
            n_items=args.n_items,
            n_annotators=args.annotators,
            seed=args.seed,
        )
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return

    if args.cmd == "aggregate":
        res = aggregate_human_evaluations(
            blinding_key_path=args.key,
            annotator_sheet_paths=args.sheets,
            reference_system=args.reference_system,
            output_dir=args.output_dir,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
