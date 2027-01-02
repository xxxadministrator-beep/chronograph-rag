# ChronoDebias (ChronoGraph-RAG v2): Mitigating Hub Bias and Temporal Conflicts in Evolving Personal Knowledge Graphs for RAG

> **Research & Engineering System** targeting *Information Processing & Management (IP&M)* / *Knowledge-Based Systems (KBS)*: upgrades **ChronoGraph-RAG** into **ChronoDebias**, combining **Degree-Debiased Semantically Gated Bidirectional Graph Expansion**, **Query Temporal Intent Gating**, **Zero-Metadata Implicit Conflict Resolution**, **Conflict-Aware 4-State CRAG with Dynamic Model Routing**, and **Honest ALCE-Style Citation Auditing**, backed by a 480-item **PKM-EvoBench** benchmark, public dataset adapters (**MultiHop-RAG**, **TimeQA**), 5 external baselines, and a publication-ready Elsevier `elsarticle` manuscript (`paper/`).

---

## ✨ ChronoDebias Core Methodology & Engineering Highlights

1. **Degree-Debiased & Semantically Gated Bidirectional 1-Hop Graph Expansion** ([`src/retrieval/graph_debias.py`](src/retrieval/graph_debias.py), [`src/indexing/hash_store.py`](src/indexing/hash_store.py), [`src/indexing/hybrid_store.py`](src/indexing/hybrid_store.py))
   - Solves **Hub-Node Pollution** in personal knowledge graphs where high-in-degree MOC/index notes ($\mathrm{deg}^-(v) > 10$) overwhelm low-degree specific targets during 1-hop `[[WikiLink]]` expansion:
     $$S_{\text{graph}}(q, v) = \sum_{u \in \mathcal{N}(v) \cap S} \frac{w_{\text{edge}}(u, v) \cdot \max\!\big(0, \cos(e_q, e_v)\big)}{\big(1 + \ln(1 + \mathrm{deg}^-(v))\big)^{\gamma}}$$
   - The stabilized denominator $\big(1 + \ln(1 + \mathrm{deg}^-(v))\big)^{\gamma}$ avoids division by zero at $\mathrm{deg}^-=0$, prevents low-degree amplification at $\mathrm{deg}^-=1$, and recovers exact un-debiased behavior at $\gamma=0$.
   - Fetches stored chunk vectors $e_v$ in one batched Qdrant `retrieve(..., with_vectors=True)` lookup (**0 extra Embedder API calls**).

2. **Query Temporal Intent Gating & Formal Recency-Alignment Scoring** ([`src/retrieval/temporal_intent.py`](src/retrieval/temporal_intent.py), [`src/retrieval/conflict.py`](src/retrieval/conflict.py))
   - Classifies each query $q$ (multilingual CN+EN deterministic or optional LLM mode) into $I(q) \in \{\texttt{latest}, \texttt{historical}, \texttt{diachronic}\}$ with continuous gating strength $\alpha(q) \in \{1.0, 0.0, 0.3\}$ and extracted `target_year`/`target_date`:
     $$S_{\text{final}}(q, c) = S_{\text{ce}}(q, c) \cdot \Big(1 - \alpha(q) + \alpha(q)\cdot \exp\!\big(-\lambda \Delta t(c)\big)\cdot \mathbb{I}_{\text{active}}(c)\Big)$$
     with $\lambda = \ln 2 / T_{1/2}$ ($T_{1/2}=365\text{d}$), dynamic corpus reference date $t_{\text{ref}} = \max_c t_c$, $\mathbb{I}_{\text{active}} \in \{1.0, 0.55\}$, and a target-year alignment boost ($1.12\times$) for `historical` queries without recency decay or deprecation penalty.

3. **Zero-Metadata Implicit Conflict Detection** ([`src/retrieval/implicit_conflict.py`](src/retrieval/implicit_conflict.py))
   - Detects cross-period contradictions **with ZERO `topic_key` and ZERO `status: deprecated` metadata** (`allow_oracle_topic_lookup=False` by default to prevent label leakage).
   - Pairs documents spanning $\ge 14$ days with high semantic similarity ($\cos \ge 0.62$) or shared parameter/entity structure, scores contradiction probability $P_{\text{contra}}(c_{\text{old}}, c_{\text{new}}) \in [0, 1]$ via pluggable backends (bilingual CN+EN structured numeric/categorical parameter divergence + tech-slot substitution + polarity-flip NLI, optional `transformers_nli`, or `llm`), guards against sibling near-twin distractors (e.g., 订单 vs 支付, staging vs prod), and emits `ConflictAlert(conflict_type="implicit")` when $P_{\text{contra}} \ge 0.55$.

4. **Conflict-Aware Four-State CRAG, Dynamic Model Routing & Honest ALCE Citation Audit** ([`src/retrieval/pipeline.py`](src/retrieval/pipeline.py), [`src/models/schema.py`](src/models/schema.py))
   - Computes bounded information-theoretic Conflict Entropy $H_{\text{conflict}} \in [0, 1]$ over Top-$K$ evidence to drive a 4-state adaptive controller: `HIGH_CONF_DIRECT`, `CONFLICT_ARBITRATION`, `LOW_CONF_REWRITE`, and `REFUSED_UNANSWERABLE`.
   - Emits `recommended_llm_tier` (`standard` 8B/14B vs conflict-triggered `flagship` 27B) for cost-effective latency–accuracy routing.
   - Replaces fallback citation injection with honest ALCE-style sentence-level lexical/numeric entailment auditing (`raw_cited_ids`, `hallucinated_citation_ids` stripped, `verified_citation_ids`, `citation_precision`, `citation_recall`).

5. **Evolution-Ready Multimodal & Incremental Sync Core** ([`src/indexing/parser.py`](src/indexing/parser.py), [`src/models/vision.py`](src/models/vision.py), [`src/retrieval/cache.py`](src/retrieval/cache.py))
   - **3-Stage Image Triage Funnel**: size/aspect filter (0 token) → `RapidOCR` for terminal/code screenshots → VLM/spatial topology synthesis for charts/diagrams, plus 2-column PDF de-scrambling and vector table-to-Markdown reconstruction.
   - **Two-Level SHA-256 Incremental Sync + Reverse-Indexed Cache Invalidation**: `file_hash` skips unchanged files in `<1ms`; `chunk_hash` set-diff reuses unchanged paragraph vectors on edits and invalidates `Doc_ID -> Cache_Key` bindings across L1/L2 caches with **0 stale reads**.

---

## 🏗️ ChronoDebias Architecture

```mermaid
flowchart TD
    subgraph Offline["Offline Multimodal Parsing & Two-Level SHA-256 Incremental Index"]
        A["Sources: 2-Col PDF / Markdown [[WikiLink]] Notes / Charts & Logs"] --> B{"Level-1 file_hash\nChange Check"}
        B -- Unchanged --> B0["<1ms Skip"]
        B -- Added/Edited --> C["2-Col De-scramble + Table-to-MD + Header Parent-Child (900/280)"]
        C --> D{"3-Stage Image Triage"}
        D -- "Small / Banner" --> D1["Filtered (0 Token)"]
        D -- "Dense Terminal/Log" --> D2["Local RapidOCR"]
        D -- "Chart / Diagram" --> D3["VLM / Topology Synthesis"]
        D2 & D3 & C --> E{"Level-2 chunk_hash\nSet-Diff"}
        E -- Unchanged Chunks --> E1["100% Vector Reuse"]
        E -- Delta Chunks --> E2["BGE-M3 Embed + Qdrant / BM25 / SQLite Graph (deg^-)"]
        E2 --> F["Doc_ID -> Cache_Key Cascade Invalidation"]
    end

    subgraph Online["Online ChronoDebias Adaptive Retrieval & Arbitration Pipeline"]
        Q["User Query q"] --> TI["Intent Router + Temporal Intent I(q) -> alpha(q)"]
        TI --> CACHE{"L1 Exact / L2 Semantic Cache"}
        CACHE -- Hit --> ANS["Grounded Answer + Honest ALCE Audit + X-Ray Trace"]
        CACHE -- Miss --> M1["Dense (BGE-M3)"] & M2["Sparse (BM25)"]
        M1 & M2 --> M3["Degree-Debiased & cos-Gated 1-Hop Graph Expansion"]
        M1 & M2 & M3 --> RRF["Weighted RRF + Parent Deduplication"]
        RRF --> CE["ONNX Cross-Encoder + Temporal Intent-Gated Scoring"]
        CE --> CRAG{"4-State Conflict-Aware CRAG\n(conf, H_conflict, Implicit+Explicit Conflicts)"}
        CRAG -- "conf < tau_low" --> RW["LOW_CONF_REWRITE (2x Expanded Recall)"] --> CE
        CRAG -- "conf < tau_refuse" --> REF["REFUSED_UNANSWERABLE (Abstention)"]
        CRAG -- "Conflicts / H_conflict >= 0.35" --> ARB["CONFLICT_ARBITRATION -> Flagship Tier (27B)"] --> AUDIT["Honest ALCE Citation Audit"] --> ANS
        CRAG -- "Clean High-Conf" --> DIR["HIGH_CONF_DIRECT -> Standard Tier (8B/14B)"] --> AUDIT
    end
```

---

## 🧪 Research Benchmarks, Evaluation Suite & Manuscript (`IP&M` / `KBS`)

### 1. PKM-EvoBench (480 Stratified Items) & Public Benchmark Adapters
- **PKM-EvoBench** ([`scripts/build_pkm_evobench.py`](scripts/build_pkm_evobench.py) → `data/pkm_evobench/`, `data/eval/pkm_evobench.json`, `data/eval/pkm_evobench_stats.json`):
  - **192 documents** across **12 engineering domains** (186 Markdown notes + 6 two-column vector-table PDFs + 24 PNG assets → **709 parent / 802 child chunks**).
  - **Power-Law Hub Topology**: **844 unique / 874 typed directed edges** (`Gini = 0.5123`, `max deg^- = 40`), stratified across incoming backlink degree buckets `1-2` (90), `3-5` (61), `6-10` (29), and `>10` (12 Hub/MOC notes).
  - **480 Stratified QA Items**: `single_hop` (90), `multi_hop` (90), `multimodal` (60), `temporal_explicit` (60), `temporal_implicit` (60, **zero** `topic_key`/`deprecated` metadata in corpus), `temporal_historical` (45), `temporal_diachronic` (30), and `unanswerable_near_ood` (45 in-domain technical abstention items).
- **Public Benchmark Adapters** ([`benchmarks/loaders.py`](benchmarks/loaders.py)): unified `BenchmarkBundle` loaders for **PKM-EvoBench**, **MultiHop-RAG** (`yixuantt/MultiHop-RAG` with citation/entity-overlap graph construction), and **TimeQA** (`hugosousa/TimeQA` / `wenhu/TimeQA` with temporal intent categorization).

### 2. External Baselines, Rigorous Metrics & Exp 1–6 Suite
- **5 External Baselines + ChronoDebias** ([`benchmarks/baselines.py`](benchmarks/baselines.py)): `NaiveDenseRAG`, `BM25PlusReranker`, `StandardCRAG` (Yan et al., 2024), `RecencyWeightedRAG`, `GraphRAGLiteBaseline` (LightRAG/HippoRAG-style dual-level PPR + cost accounting), and `ChronoDebiasWrapper`.
- **Academic Metrics & Statistical Tests** ([`benchmarks/eval_metrics.py`](benchmarks/eval_metrics.py)): Hit@1/5, MRR@5, Multi-Hop Full Recall@5, Hub False-Positive Ratio@5, Degree-Bucketed Hit@1, Explicit/Implicit/Historical/Diachronic Accuracy, Zero-Metadata Implicit Conflict F1, Near-OOD Abstention F1, ALCE Citation Precision/Recall, plus **paired $t$-test & Wilcoxon signed-rank test**.
- **Heterogeneous External Judge & Blind Human Evaluation** ([`benchmarks/judge.py`](benchmarks/judge.py), [`benchmarks/human_eval.py`](benchmarks/human_eval.py)): OpenAI-compatible external/dual-judge consensus evaluator (`GPT-4o` / `DeepSeek-R1` / `Claude`) + 100-item dual-annotator blind export & Cohen's / Fleiss' $\kappa$ aggregation.
- **Unified Runner, 300-DPI Plotter, Colab Notebook & Elsevier Manuscript**:
  - [`scripts/run_paper_experiments.py`](scripts/run_paper_experiments.py): Exp 1 (Main), Exp 2 (Single-Variable Ablations), Exp 3 (Degree-Bucket Hub Bias & $\gamma$ Sweep), Exp 4 (4-Subset Temporal Robustness), Exp 5 (10%–50% Incremental Edit Scaling & Routing Pareto), Exp 6 (Error Taxonomy & Curated Case Studies) + LaTeX tables.
  - [`scripts/plot_paper_figures.py`](scripts/plot_paper_figures.py) → `paper/figures/fig_exp*.{pdf,png}` (300-DPI Elsevier styling).
  - [`notebooks/colab_paper_experiments.ipynb`](notebooks/colab_paper_experiments.ipynb): full A100/L4 GPU reproduction notebook.
  - [`paper/`](paper/): complete 6-section Elsevier `elsarticle` manuscript (`paper/main.tex`, `paper/sections/01..06*.tex`, `paper/references.bib` with 63 verified references, `paper/README_SUBMISSION.md`).

---

## 📊 Legacy v1.0 Benchmark Results (80-Item / 40-Item Corpus on NVIDIA A100-SXM4-40GB & L4)

> **Historical Baseline Attribution**: The tables below preserve the verified **v1.0 ChronoGraph-RAG** benchmarks on the original 26-doc / 80-item corpus (`data/corpus/`, `data/eval/golden_qa.json`, preserved untouched for backward compatibility). For the de-saturated 480-item **PKM-EvoBench** and public **MultiHop-RAG** / **TimeQA** experiments (Exp 1–6), run `scripts/run_paper_experiments.py` or [`notebooks/colab_paper_experiments.ipynb`](notebooks/colab_paper_experiments.ipynb).
> - **Environment**: `NVIDIA A100-SXM4-40GB` (`Q4_K_M` 4-bit, `Qwen3.8-27B`, `think=False`) + `ONNXRuntime CUDAExecutionProvider`; latency figures are hardware- and quantization-specific and are not compared across GPUs.

### 1. v1.0 Six-Stage Ablation (80-Item Legacy Corpus, A100-SXM4-40GB)

| 实验阶段 | Hit@1 | Hit@5 | MRR@5 | 双链多跳全召回@5 | 上下文关键事实覆盖@5 | 新版优先率 (防过期) | 无答案拒答率 | 平均检索耗时 (A100) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| S1 基线：纯稠密向量 (`BGE-M3`) + 子块平铺 | 83.82% | 100.0% | 0.9142 | 87.50% | 74.83% | 21.43% | 0.0% | 177.6 ms |
| S2 `+ BM25` 稀疏混合检索 (RRF 粗排) | 83.82% | 100.0% | 0.9142 | 87.50% | 74.83% | 21.43% | 0.0% | 8.9 ms* |
| S3 `+ Parent-Child` 标题树父子块上下文还原 | 83.82% | 100.0% | 0.9142 | 93.75% | 98.64% | 21.43% | 0.0% | 13.7 ms* |
| S4 `+ [[双链]] 1-Hop` 双向图谱扩散 (无精排) | *69.12%* | 100.0% | *0.8346* | 93.75% | 97.96% | 21.43% | 0.0% | 16.5 ms* |
| S5 `+ ONNX CUDA BGE-Reranker` 交叉编码精排 | 88.24% | 100.0% | 0.9412 | **100.0%** | 98.64% | 42.86% | 0.0% | 493.9 ms |
| **S6 完整 ChronoGraph v1.0（`+ 时序衰减冲突消解 & CRAG`）** | **98.53%** | **100.0%** | **0.9926** | **100.0%** | **99.32%** | **92.86%** | **100.0%** | **838.6 ms** |

> *Motivating Observation for ChronoDebias*: Notice how un-debiased S4 graph expansion degraded `Hit@1` (`83.82% -> 69.12%`) due to high-in-degree hub pollution—directly motivating ChronoDebias's degree-debiased + semantically gated graph expansion!

### 2. v1.0 Stratified 40-Item E2E (`Qwen3.8-27B 4-bit`, A100) & Incremental Sync / Cache
- **40-Item Stratified E2E Accuracy**: Keyword Accuracy `98.48%`, Numeric Faithfulness `91.00%`, Abstention Accuracy `100.0%` (8/8, 0% false refusal), RAGAS (`Qwen3.8-27B` judge): `Faithfulness=1.0000`, `Answer Relevancy=1.0000`, `Context Precision=0.9922`; A100 Latency `P50=3.16s` / `P95=5.80s`.
- **Two-Level SHA-256 Incremental Sync (A100)**: Full cold build `228.8s` → No-op `file_hash` scan `75.9ms` → Single-doc edit `chunk_hash` incremental update `178.3ms` (`-99.9%`, `66.7%` chunk reuse on modified doc).
- **Layered Cache & Reverse-Index Invalidation (A100)**: Cold `3,180.5ms` → L1 exact hit `0.65ms` → L2 semantic hit (`sim=0.988`) `13.13ms`, verified **0 stale reads** on edit.

### 3. v1.0 Same-GPU 4-Model × 3-Round Matrix (NVIDIA L4 · Fixed `qwen3.8:27b` Judge · 180 Runs)

| 模型 (`Ollama Tag`) | 参数量 & 量化 | 权重体积 | 事实准确率 (3轮 Mean±Std) | 单跳 / 多模态 | 双链多跳 | 时序冲突 | 拒答 / 引用 | RAGAS (F / R / CP) | L4 同卡 P50 延迟 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen3:8b` | 8.2B `Q4_K_M` | 4.87 GB | 93.33% ± 2.31% | 100% / 100% | 83.33% | 91.67% | 100% / 100% | 1.00 / 1.00 / 1.00 | **2,448 ms** |
| `gemma3:12b` | 11.8B `Q4_K_M` | 7.60 GB | 92.00% ± 0.00% | 100% / 100% | 83.33% | 87.50% | 100% / 100% | 1.00 / 0.992 / 0.983 | 6,773 ms |
| `qwen3:14b` | 14.8B `Q4_K_M` | 8.64 GB | 92.00% ± 0.00% | 100% / 100% | **100.0%** | 75.00% | 100% / 100% | 1.00 / 1.00 / 1.00 | **3,029 ms** |
| **`qwen3.8:27b`** | 27.3B `Q4_K_M` | 16.52 GB | **100.00% ± 0.00%** | **100% / 100%** | **100.0%** | **100.0%** | **100% / 100%** | **1.00 / 1.00 / 0.999** | 6,470 ms |

> Directly motivates ChronoDebias's conflict-triggered dynamic routing (`recommended_llm_tier`): standard 8B/14B (`2.4–3.0s`) for `HIGH_CONF_DIRECT` queries, escalating to flagship 27B only on `CONFLICT_ARBITRATION`. Full report: [`data/eval/multimodel_matrix_report.md`](data/eval/multimodel_matrix_report.md).

---

## 🚀 Quick Start

### 1. Run Unit & Scientific-Rigor Tests (12/12 Tests)
```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_core_engineering.py tests\test_chronodebias.py -v
```

### 2. Build PKM-EvoBench (480 Items) & Run Exp 1–6 Paper Experiments
```powershell
# Generate 192-doc PKM-EvoBench corpus, 480 QA items & graph stats
.\.venv\Scripts\python.exe scripts\build_pkm_evobench.py

# Run Exp 1-6 (retrieval_only with local Ollama BGE-M3 + ONNX bge-reranker-base, or fast --mode smoke)
.\.venv\Scripts\python.exe scripts\run_paper_experiments.py --exp 1,2,3,4,5,6 --dataset pkm_evobench --mode retrieval_only --embedder ollama --reranker onnx --output-dir data/eval/paper_results

# Generate 300-DPI Elsevier PDF + PNG figures in paper/figures/
.\.venv\Scripts\python.exe scripts\plot_paper_figures.py --input-dir data/eval/paper_results --output-dir paper/figures

# Export / aggregate 100-item dual-annotator blind evaluation (Cohen's & Fleiss' Kappa)
.\.venv\Scripts\python.exe benchmarks\human_eval.py self-test
```

### 3. Launch ChronoDebias FastAPI & Interactive X-Ray Web Workbench
```powershell
.\scripts\start_server.ps1
# Open http://127.0.0.1:8000 — toggle degree debiasing + gamma slider (0.0..2.0), temporal intent gate,
# zero-metadata implicit conflict detection, inspect CRAG 4-state badges, H_conflict, deg^- hub stats, and ALCE audit.
```

### 4. Cloud GPU (Colab A100 / L4) Full Paper Reproduction
Open [`notebooks/colab_paper_experiments.ipynb`](notebooks/colab_paper_experiments.ipynb) for full 480-query E2E + External Heterogeneous Judge runs (legacy 40-item notebook preserved at [`notebooks/colab_nvidia_gpu_benchmark.ipynb`](notebooks/colab_nvidia_gpu_benchmark.ipynb)).
