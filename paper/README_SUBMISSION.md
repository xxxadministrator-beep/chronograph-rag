# ChronoDebias — Elsevier Manuscript Submission & Reproducibility Guide

This directory contains the complete Elsevier `elsarticle` LaTeX manuscript targeting **Information Processing & Management (IP&M)** and **Knowledge-Based Systems (KBS)**.

## 1. Directory Layout

```text
paper/
├── main.tex                          # Master Elsevier elsarticle driver (Highlights, Structured Abstract, Keywords)
├── references.bib                    # 100% web-verified BibTeX bibliography (63 entries)
├── README_SUBMISSION.md              # This guide
├── sections/
│   ├── 01_introduction.tex           # Motivation, TikZ Failure-Mode Figure, 4 Contributions
│   ├── 02_related_work.tex           # 3 Literature Threads + 6-Dimension Comparative Feature Matrix
│   ├── 03_methodology.tex            # Formal Equations, Proposition 1, Algorithm 1, TikZ Architecture, Sec 3.5 Engineering
│   ├── 04_experimental_setup.tex     # PKM-EvoBench, MultiHop-RAG/TimeQA, 5 Baselines, Metrics, Judge/Human Eval, Stats
│   ├── 05_results_analysis.tex       # RQ1-RQ6 analysis wired to tables/*.tex and figures/*.pdf
│   └── 06_discussion_conclusion.tex  # Hub-Recency Coupling, Practical Implications, 5 Limitations, Ethics, Conclusion
├── tables/
│   ├── table_dataset_stats.tex       # PKM-EvoBench corpus, graph degree buckets & 480-query breakdown
│   ├── table_exp1_main.tex           # Exp 1: Main baseline comparison + MultiHop-RAG / TimeQA
│   ├── table_exp2_ablation.tex       # Exp 2: 7 single-variable ablations (use_cache=False)
│   ├── table_exp3_hub_bias.tex       # Exp 3: Degree-bucketed Hit@1 & gamma sensitivity sweep
│   ├── table_exp4_temporal.tex       # Exp 4: Explicit / Implicit / Historical / Diachronic breakdown
│   ├── table_exp5_efficiency.tex     # Exp 5: 10%-50% incremental sync & dynamic LLM routing Pareto
│   ├── table_exp6_error_taxonomy.tex # Exp 6: Residual error taxonomy across systems
│   └── table_human_eval.tex          # Dual-annotator 100-item blind review + Cohen's/Fleiss' Kappa
└── figures/                          # Populated by scripts/plot_paper_figures.py (300-DPI PDF + PNG)
    ├── fig_exp3_hub_bias.pdf
    ├── fig_exp4_temporal_robustness.pdf
    ├── fig_exp5_efficiency_pareto.pdf
    └── fig_exp6_error_taxonomy.pdf
```

## 2. Switching Between IP&M and KBS Formatting

Edit the top of `paper/main.tex`:

1. **Journal Name:**
   - Default (IP&M): `\journal{Information Processing \& Management}`
   - For KBS: comment the IP&M line and uncomment `\journal{Knowledge-Based Systems}` (and optionally swap `\title{...}` to the KBS-focused alternative noted in comments).
2. **Submission vs. Print Preview Layout:**
   - Initial peer review submission (single-column, 12pt double-spaced):
     `\documentclass[preprint,12pt,authoryear]{elsarticle}`
   - Compact review copy:
     `\documentclass[review,3p,times,authoryear]{elsarticle}`
   - Two-column final journal layout preview (check 14--16 page budget):
     `\documentclass[final,5p,times,twocolumn,authoryear]{elsarticle}`
3. **Double-Blind Anonymization:**
   - Both IP&M and KBS use double-blind review; `main.tex` ships anonymized (`Anonymous Author(s)`). Replace the `\author` and `\affiliation` blocks only upon camera-ready acceptance.
4. **Elsevier Highlights Check:**
   - Both IP&M and KBS require 3--5 bullet points in `\begin{highlights}` with **each bullet <= 85 characters including spaces**. All 5 bullets in `main.tex` are pre-verified <= 80 characters.

## 3. Compiling the Manuscript (`pdflatex` / `bibtex` / Overleaf)

### Local TeX Live / MiKTeX
```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
*(Or using `latexmk`: `latexmk -pdf -bibtex main.tex`.)*

### Overleaf Upload
1. Zip the entire `paper/` directory (`main.tex`, `references.bib`, `sections/`, `tables/`, `figures/`).
2. Upload to Overleaf and ensure **Compiler = pdfLaTeX** and **Main document = `main.tex`**.
3. `elsarticle.cls` and `elsarticle-harv.bst` are built into Overleaf's TeX Live distribution.
4. Note: `main.tex` uses `\IfFileExists{figures/...}` guards so the manuscript compiles cleanly even before GPU figures are generated; once `figures/*.pdf` are present, they render automatically.

## 4. Plugging In Full NVIDIA A100 / L4 Experimental Results

Every placeholder marked `[TBD: Full A100 Run]` corresponds to a real output of our reproducible experiment runner. **Never enter hand-estimated numbers.**

1. **Run Full GPU Experiments (Colab A100-40GB / L4-24GB or Local GPU):**
   - Open `notebooks/colab_paper_experiments.ipynb` (recommended for A100/L4), or execute directly:
   ```bash
   # Ensure Ollama models (bge-m3, qwen3:8b, qwen3:14b, gemma3:12b, qwen3.8:27b, qwen2.5vl:7b)
   # and external judge env vars (JUDGE_API_BASE, JUDGE_API_KEY, JUDGE_MODEL) are set.
   python scripts/run_paper_experiments.py \
       --exp 1,2,3,4,5,6 \
       --dataset pkm_evobench \
       --mode e2e \
       --embedder ollama \
       --output-dir data/eval/paper_results
   ```
   - Run external validity benchmarks:
   ```bash
   python scripts/run_paper_experiments.py --exp 1,3 --dataset multihop_rag --mode e2e --embedder ollama --output-dir data/eval/paper_results
   python scripts/run_paper_experiments.py --exp 1,4 --dataset timeqa --mode e2e --embedder ollama --output-dir data/eval/paper_results
   ```
2. **Generate 300-DPI Elsevier Figures:**
   ```bash
   python scripts/plot_paper_figures.py \
       --input-dir data/eval/paper_results \
       --output-dir paper/figures
   ```
3. **Sync Exported LaTeX Tables:**
   - Copy generated `.tex` tables from `data/eval/paper_results/tables/` into `paper/tables/` (verifying column alignment and replacing `[TBD: Full A100 Run]` cells in `paper/main.tex` Abstract and `paper/sections/05_results_analysis.tex`).
4. **Dual-Annotator Blind Review (100 Items):**
   - Export blind annotation sheets with `benchmarks/human_eval.py`, collect independent labels from two annotators, compute Cohen's $\kappa$, and record the exact $\kappa$ and human-adjudicated scores in Section 5.1.

## 5. Pre-Submission Quality Checklist

- [ ] All `[TBD: ...]` tags removed after full A100/L4 GPU run and dual-annotator review.
- [ ] Every `\cite`, `\citep`, `\citet` key resolves with zero BibTeX warnings.
- [ ] All figures render crisply at >= 300 DPI (`pdf` vector format) with legible axis labels at two-column scale.
- [ ] All statistical significance markers (`*` $p<0.05$, `**` $p<0.01$) match exact Benjamini--Hochberg FDR-corrected p-values from `data/eval/paper_results/`.
- [ ] Hardware & quantization comparability disclaimer preserved in Section 4.5 and Table captions.
- [ ] Author names, repository URLs, and acknowledgments remain anonymized for double-blind submission.
