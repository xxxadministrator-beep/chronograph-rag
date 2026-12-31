from __future__ import annotations

import math
import os
from pathlib import Path
import re
from typing import List, Tuple
import jieba
import numpy as np

from src.config import PROJECT_ROOT


class BaseReranker:
    name: str = "base"

    def score_pairs(self, query: str, passages: List[str]) -> List[float]:
        raise NotImplementedError


class OnnxCrossEncoderReranker(BaseReranker):
    """
    Real Neural Cross-Encoder Reranker using ONNX Runtime (Xenova/bge-reranker-base INT8 quantized).
    Downloads automatically via hf-mirror.com / huggingface.co on first use and runs locally on multi-core CPU.
    """

    name = "onnx_bge_reranker_base"

    def __init__(
        self,
        repo_id: str = "Xenova/bge-reranker-base",
        cache_dir: Path | None = None,
        max_length: int = 256,
    ) -> None:
        self.repo_id = repo_id
        self.max_length = max_length
        self.model_dir = cache_dir or (PROJECT_ROOT / "data" / "models" / "bge-reranker-base-onnx")
        self._session = None
        self._tokenizer = None
        self._input_names: List[str] = []
        self.active_provider: str = "CPUExecutionProvider"
        self._load_model()

    def _load_model(self) -> None:
        import sys
        import httpx
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.model_dir.mkdir(parents=True, exist_ok=True)
        files_needed = ["tokenizer.json", "onnx/model_quantized.onnx"]

        prefer_hf = bool(os.environ.get("COLAB_RELEASE_TAG")) or sys.platform.startswith("linux")

        for fname in files_needed:
            local_target = self.model_dir / fname
            if not local_target.exists() or local_target.stat().st_size == 0:
                local_target.parent.mkdir(parents=True, exist_ok=True)
                tmp_target = local_target.with_suffix(".downloading")
                ms_url = (
                    f"https://modelscope.cn/api/v1/models/{self.repo_id}/repo"
                    f"?Revision=master&FilePath={fname}"
                )
                hf_url = f"https://huggingface.co/{self.repo_id}/resolve/main/{fname}"
                urls = [hf_url, ms_url] if prefer_hf else [ms_url, hf_url]
                downloaded = False
                for url in urls:
                    try:
                        with httpx.Client(follow_redirects=True, timeout=180.0) as client:
                            with client.stream("GET", url) as resp:
                                resp.raise_for_status()
                                with open(tmp_target, "wb") as f:
                                    for chunk in resp.iter_bytes(chunk_size=1024 * 512):
                                        f.write(chunk)
                        tmp_target.replace(local_target)
                        downloaded = True
                        break
                    except Exception:
                        if tmp_target.exists():
                            tmp_target.unlink()

                if not downloaded:
                    from huggingface_hub import hf_hub_download
                    hf_hub_download(
                        repo_id=self.repo_id,
                        filename=fname,
                        local_dir=str(self.model_dir),
                    )

        raw_tok = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self._tokenizer = raw_tok.compile() if hasattr(raw_tok, "compile") else raw_tok

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(4, (os.cpu_count() or 8) // 2)
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        avail_providers = ort.get_available_providers()
        if "CUDAExecutionProvider" in avail_providers:
            providers = [
                (
                    "CUDAExecutionProvider",
                    {
                        "gpu_mem_limit": 2 * 1024 * 1024 * 1024,
                        "arena_extend_strategy": "kSameAsRequested",
                    },
                ),
                "CPUExecutionProvider",
            ]
        else:
            providers = ["CPUExecutionProvider"]
        self._session = ort.InferenceSession(
            str(self.model_dir / "onnx" / "model_quantized.onnx"),
            sess_options=sess_opts,
            providers=providers,
        )
        self.active_provider = self._session.get_providers()[0]
        self._input_names = [inp.name for inp in self._session.get_inputs()]

    def score_pairs(self, query: str, passages: List[str]) -> List[float]:
        if not passages:
            return []
        assert self._tokenizer is not None and self._session is not None

        pairs: List[Tuple[str, str]] = [(query[:200], p[:650]) for p in passages]
        encodings = self._tokenizer.encode_batch(pairs)

        truncated_ids = [list(e.ids[: self.max_length]) for e in encodings]
        # Ensure closing </s> token (id=2) is preserved if truncated
        for seq in truncated_ids:
            if seq and seq[-1] != 2:
                seq[-1] = 2

        batch_max = max(len(seq) for seq in truncated_ids)
        bsz = len(truncated_ids)
        input_ids = np.ones((bsz, batch_max), dtype=np.int64)  # pad_id = 1 for XLM-RoBERTa (<pad>)
        attention_mask = np.zeros((bsz, batch_max), dtype=np.int64)

        for row_i, seq in enumerate(truncated_ids):
            slen = len(seq)
            input_ids[row_i, :slen] = seq
            attention_mask[row_i, :slen] = 1

        feed = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        outputs = self._session.run(None, feed)
        logits = np.asarray(outputs[0]).reshape(-1)
        # Sigmoid calibration into (0, 1) confidence
        probs = 1.0 / (1.0 + np.exp(-logits))
        return [float(x) for x in probs]


class LexicalCoverageReranker(BaseReranker):
    """Lightweight deterministic fallback / baseline reranker using exact phrase, entity & token overlap."""

    name = "lexical_coverage_reranker"

    def score_pairs(self, query: str, passages: List[str]) -> List[float]:
        q_tokens = [t.lower() for t in jieba.lcut_for_search(query) if len(t.strip()) > 1]
        q_alnum = set(re.findall(r"[a-zA-Z0-9_\-\.]+", query.lower()))
        if not q_tokens:
            return [0.5 for _ in passages]
        scores: List[float] = []
        for p in passages:
            p_low = p.lower()
            hit = sum(1 for t in q_tokens if t in p_low)
            coverage = hit / len(q_tokens)
            alnum_bonus = 0.0
            if q_alnum:
                alnum_hit = sum(1 for a in q_alnum if a in p_low)
                alnum_bonus = 0.2 * (alnum_hit / len(q_alnum))
            score = 1.0 / (1.0 + math.exp(-4.0 * (coverage + alnum_bonus - 0.35)))
            scores.append(float(score))
        return scores


def create_reranker(cfg: dict) -> BaseReranker:
    m_cfg = cfg["models"]
    provider = m_cfg.get("reranker_provider", "onnx_cross_encoder")
    if provider == "onnx_cross_encoder":
        try:
            return OnnxCrossEncoderReranker(
                repo_id=m_cfg.get("reranker_model_repo", "Xenova/bge-reranker-base")
            )
        except Exception as exc:
            print(f"[WARN] ONNX Cross-Encoder unavailable ({exc}), falling back to LexicalCoverageReranker.")
            return LexicalCoverageReranker()
    return LexicalCoverageReranker()
