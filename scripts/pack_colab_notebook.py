from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_UPLOAD_DIR = Path(
    r"C:\Users\xulel\.gemini\antigravity\brain\07c91024-d278-4a21-b2b8-31fe54283669\browser_sandbox\uploads"
)

INCLUDE_REL_FILES = [
    "config.yaml",
    "requirements.txt",
    "src/__init__.py",
    "src/config.py",
    "src/models/__init__.py",
    "src/models/schema.py",
    "src/models/embedder.py",
    "src/models/reranker.py",
    "src/models/vision.py",
    "src/models/llm.py",
    "src/indexing/__init__.py",
    "src/indexing/parser.py",
    "src/indexing/hash_store.py",
    "src/indexing/hybrid_store.py",
    "src/retrieval/__init__.py",
    "src/retrieval/cache.py",
    "src/retrieval/conflict.py",
    "src/retrieval/pipeline.py",
    "src/api/__init__.py",
    "src/api/app.py",
    "src/api/static/index.html",
    "scripts/build_corpus.py",
    "scripts/run_ablation.py",
    "tests/test_core_engineering.py",
]


def build_zip_b64() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in INCLUDE_REL_FILES:
            fp = PROJECT_ROOT / rel
            if not fp.exists():
                raise FileNotFoundError(f"Missing required project file: {fp}")
            zf.write(fp, arcname=rel)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_self_contained_notebook(zip_b64: str) -> dict:
    cell_setup_and_run = f'''# ChronoGraph-RAG — NVIDIA GPU Full Multimodal Benchmark (with Guaranteed Auto-Stop Runtime)
import base64, io, json, os, subprocess, sys, time, traceback, zipfile
from pathlib import Path

WORK_DIR = Path("/content/chronograph-rag")
PROJECT_ZIP_B64 = "{zip_b64}"

def run_cmd(cmd, cwd=None, check=True):
    print(f"\\n>>> $ {{cmd}}", flush=True)
    proc = subprocess.Popen(
        cmd, shell=True, cwd=cwd,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    lines = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = proc.wait()
    if check and rc != 0:
        raise RuntimeError(f"Command failed (rc={{rc}}): {{cmd}}")
    return rc, "".join(lines)

ollama_proc = None
bundle_out = Path("/content/chronograph_nvidia_gpu_results.json")

try:
    # 1. Verify NVIDIA GPU
    _, smi_full = run_cmd("nvidia-smi")
    _, smi_csv = run_cmd("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits")
    gpu_parts = [p.strip() for p in smi_csv.strip().splitlines()[0].split(",")]
    gpu_name = gpu_parts[0]
    gpu_vram_mb = int(float(gpu_parts[1]))
    print(f"\\n[GPU VERIFIED] {{gpu_name}} | VRAM = {{gpu_vram_mb}} MiB", flush=True)

    # Select best native Multimodal VLM & E2E evaluation depth for this NVIDIA GPU
    vlm_model = "qwen2.5vl:7b" if gpu_vram_mb >= 20000 else "qwen2.5vl:3b"
    e2e_flag = "--e2e-all" if gpu_vram_mb >= 38000 else "--e2e-per-cat=8"
    print(f"[PLAN] VLM={{vlm_model}} | LLM=qwen3:8b | Embed=bge-m3 | Reranker=BGE-Reranker-Base(CUDA) | Eval={{e2e_flag}}", flush=True)

    # 2. Unpack source project
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(PROJECT_ZIP_B64)), "r") as zf:
        zf.extractall(WORK_DIR)
    print(f"[UNPACKED] Extracted {{len(list(WORK_DIR.rglob('*')))}} files into {{WORK_DIR}}", flush=True)

    # 3. Install Linux CJK fonts (for Matplotlib/Pillow/PyMuPDF) + zstd + Python CUDA deps
    run_cmd("apt-get update -qq && apt-get install -qq -y fonts-wqy-zenhei fonts-noto-cjk zstd pciutils > /dev/null")
    run_cmd(
        "pip install -q fastapi uvicorn pydantic python-multipart qdrant-client rank-bm25 jieba "
        "pymupdf pillow matplotlib rapidocr-onnxruntime onnxruntime-gpu tokenizers huggingface-hub "
        "httpx pyyaml numpy networkx pytest"
    )

    # 4. Install & start Ollama on NVIDIA CUDA GPU
    run_cmd("curl -fsSL https://ollama.com/install.sh | sh")
    env_ol = os.environ.copy()
    env_ol["OLLAMA_HOST"] = "127.0.0.1:11434"
    env_ol["OLLAMA_MAX_LOADED_MODELS"] = "3"
    ollama_log = open("/content/ollama_cuda.log", "w")
    ollama_proc = subprocess.Popen(["ollama", "serve"], env=env_ol, stdout=ollama_log, stderr=subprocess.STDOUT)
    time.sleep(4)

    # Pull real BGE-M3 + Native Qwen2.5-VL + Qwen3-8B
    run_cmd("ollama pull bge-m3")
    run_cmd(f"ollama pull {{vlm_model}}")
    run_cmd("ollama pull qwen3:8b")
    run_cmd("ollama list")

    # 5. Build multimodal corpus & run engineering unit tests
    run_cmd("python3 scripts/build_corpus.py", cwd=WORK_DIR)
    _, pytest_out = run_cmd("pytest tests/test_core_engineering.py -v", cwd=WORK_DIR)

    # 6. Run full 6-stage ablation + Native VLM + NVIDIA GPU E2E evaluation
    run_cmd(f"python3 -u scripts/run_ablation.py {{e2e_flag}}", cwd=WORK_DIR)

    # 7. Bundle & emit complete real results
    ab_json = json.loads((WORK_DIR / "data/eval/ablation_results.json").read_text(encoding="utf-8"))
    ab_md = (WORK_DIR / "data/eval/ablation_report.md").read_text(encoding="utf-8")
    bundle = {{
        "nvidia_smi": smi_full.strip(),
        "pytest_output": pytest_out.strip(),
        "ablation_results": ab_json,
        "ablation_report_md": ab_md,
    }}
    bundle_out.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\\n<<<BEGIN_ABLATION_JSON>>>", flush=True)
    print(json.dumps(ab_json, ensure_ascii=False), flush=True)
    print("<<<END_ABLATION_JSON>>>", flush=True)
    print("\\n<<<BEGIN_ABLATION_MD>>>", flush=True)
    print(ab_md, flush=True)
    print("<<<END_ABLATION_MD>>>", flush=True)

    # Trigger single clean browser file download
    try:
        from google.colab import files
        files.download(str(bundle_out))
        print("\\n[DOWNLOAD] Triggered browser download of chronograph_nvidia_gpu_results.json. Waiting 15s...", flush=True)
        time.sleep(15)
    except Exception as dl_exc:
        print(f"[WARN] files.download skipped: {{dl_exc}}", flush=True)

except Exception as e:
    print("\\n[ERROR] Benchmark encountered an exception:", flush=True)
    traceback.print_exc()
finally:
    if ollama_proc is not None:
        try:
            ollama_proc.terminate()
        except Exception:
            pass
    print("\\n=== [AUTO-STOP] Automatically unassigning & stopping NVIDIA GPU runtime! ===", flush=True)
    time.sleep(2)
    try:
        from google.colab import runtime
        runtime.unassign()
    except Exception as u_exc:
        print(f"[INFO] runtime.unassign() notice: {{u_exc}}", flush=True)
'''

    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {
                "name": "chronograph_rag_colab_nvidia_gpu.ipynb",
                "provenance": [],
                "gpuType": "A100",
            },
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
            },
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# ChronoGraph-RAG — NVIDIA GPU (A100 / L4 / T4) 全量多模态消融评测（运行完毕自动停卡）\n",
                    "\n",
                    "本 Notebook 内嵌项目完整源码，在分配最高配 NVIDIA GPU 后自动执行：\n",
                    "1. 校验 `nvidia-smi` 显卡型号与显存，自动适配 `Qwen2.5-VL-7B`（>=20GB 显存）或 `3B` + `BGE-M3` + `Qwen3-8B` + `ONNX CUDA BGE-Reranker-Base`；\n",
                    "2. 生成真实多模态语料并通过全部核心工程单元测试；\n",
                    "3. 运行 80 题 6 阶段消融实验与端到端生成评测，输出并下载完整实测 JSON；\n",
                    "4. **`finally` 块自动调用 `google.colab.runtime.unassign()` 释放显卡，确保不浪费算力单元！**\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in cell_setup_and_run.splitlines()],
            },
        ],
    }


def main() -> None:
    zip_b64 = build_zip_b64()
    nb = make_self_contained_notebook(zip_b64)
    ARTIFACT_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    staged_path = ARTIFACT_UPLOAD_DIR / "chronograph_rag_colab_nvidia_gpu.ipynb"
    staged_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")

    # Also update clean GitHub notebook in notebooks/colab_nvidia_gpu_benchmark.ipynb
    clean_nb = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": nb["metadata"],
        "cells": [
            nb["cells"][0],
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Clone from GitHub & run full NVIDIA GPU benchmark with guaranteed auto-stop\n",
                    "!nvidia-smi\n",
                    "!git clone https://github.com/xxxadministrator-beep/chronograph-rag.git /content/chronograph-rag\n",
                    "%cd /content/chronograph-rag\n",
                    "!apt-get update -qq && apt-get install -qq -y fonts-wqy-zenhei fonts-noto-cjk zstd pciutils > /dev/null\n",
                    "!pip install -q -r requirements.txt onnxruntime-gpu\n",
                    "!curl -fsSL https://ollama.com/install.sh | sh\n",
                    "import subprocess, time\n",
                    "p = subprocess.Popen(['ollama', 'serve'])\n",
                    "time.sleep(4)\n",
                    "!ollama pull bge-m3 && ollama pull qwen2.5vl:7b && ollama pull qwen3:8b\n",
                    "try:\n",
                    "    !python3 scripts/build_corpus.py\n",
                    "    !pytest tests/test_core_engineering.py -v\n",
                    "    !python3 -u scripts/run_ablation.py --e2e-all\n",
                    "finally:\n",
                    "    p.terminate()\n",
                    "    from google.colab import runtime\n",
                    "    runtime.unassign()\n",
                ],
            },
        ],
    }
    (PROJECT_ROOT / "notebooks" / "colab_nvidia_gpu_benchmark.ipynb").write_text(
        json.dumps(clean_nb, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"Staged self-contained notebook ({staged_path.stat().st_size / 1024:.1f} KB) at: {staged_path}")


if __name__ == "__main__":
    main()
