"""
Heterogeneous External LLM-as-a-Judge & Dual-Judge Consensus Evaluator for ChronoDebias.

Eliminates same-family self-preference bias and single-shot fallback inflation:
  - Supports OpenAI-compatible external judge APIs (GPT-4o / DeepSeek-R1 / Claude via
    env vars `JUDGE_API_BASE`, `JUDGE_API_KEY`, `JUDGE_MODEL`).
  - Supports Dual-Judge Consensus mode (`JUDGE_SECONDARY_API_BASE`,
    `JUDGE_SECONDARY_API_KEY`, `JUDGE_SECONDARY_MODEL`), reporting consensus mean,
    per-judge breakdown, inter-judge MAE, and high-disagreement adjudication flags.
  - Supports Cross-Family Local Ollama Judge fallback (`JUDGE_OLLAMA_URL`,
    `JUDGE_OLLAMA_MODEL`), explicitly warning if judge shares model family with generator.
  - Implements rigorous 4-dimension evaluation:
      1. Claim-Decomposition Faithfulness (atomic claims -> per-claim verification -> ratio)
      2. Answer Relevancy (structured 0-1 rubric)
      3. Context Precision (per-chunk relevance judgments -> exact Average Precision AP@K)
      4. Temporal Correctness (aligned to query temporal_intent: latest/historical/diachronic)
  - NEVER uses a fake 0.9 fallback on API/parse failure; failed judgments are explicitly marked
    `valid=False` with error diagnostics and excluded from valid score averages.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx
import numpy as np

from benchmarks.eval_metrics import (
    _extract_content_tokens,
    _split_factual_sentences,
    evaluate_temporal_answer_accuracy,
)


THINK_TAG_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _infer_model_family(model_name: str) -> str:
    low = (model_name or "").lower()
    for fam in ("gpt", "claude", "deepseek", "qwen", "gemma", "llama", "mistral", "yi", "glm", "gemini"):
        if fam in low:
            return fam
    return low.split(":")[0].split("-")[0] or "unknown"


@dataclass
class JudgeBackendConfig:
    provider: str  # "openai_compat" | "ollama" | "deterministic_smoke"
    model: str
    api_base: str = ""
    api_key: str = ""
    timeout_s: float = 90.0
    temperature: float = 0.0
    label: str = ""

    def __post_init__(self) -> None:
        if not self.label:
            self.label = f"{self.provider}:{self.model}"
        self.api_base = self.api_base.rstrip("/")

    @property
    def family(self) -> str:
        return _infer_model_family(self.model)


class SingleJudgeClient:
    """Executes structured claim-decomposition & rubric prompts against a single judge backend."""

    def __init__(self, config: JudgeBackendConfig) -> None:
        self.config = config
        self._client = httpx.Client(timeout=config.timeout_s)

    def _call_json(self, system_prompt: str, user_prompt: str, max_tokens: int = 700) -> Dict[str, Any]:
        if self.config.provider == "openai_compat":
            headers = {"Content-Type": "application/json"}
            if self.config.api_key:
                headers["Authorization"] = f"Bearer {self.config.api_key}"
            payload: Dict[str, Any] = {
                "model": self.config.model,
                "temperature": self.config.temperature,
                "max_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            # Request JSON object where supported (OpenAI / DeepSeek / OpenRouter)
            if "deepseek-reasoner" not in self.config.model.lower():
                payload["response_format"] = {"type": "json_object"}
            resp = self._client.post(
                f"{self.config.api_base}/chat/completions",
                headers=headers,
                json=payload,
            )
            if resp.status_code == 400 and "response_format" in payload:
                payload.pop("response_format", None)
                resp = self._client.post(
                    f"{self.config.api_base}/chat/completions",
                    headers=headers,
                    json=payload,
                )
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"]
            return self._parse_json(raw)

        if self.config.provider == "ollama":
            payload = {
                "model": self.config.model,
                "stream": False,
                "format": "json",
                "options": {
                    "num_ctx": 6144,
                    "num_predict": max_tokens,
                    "temperature": self.config.temperature,
                },
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if any(h in self.config.model.lower() for h in ("qwen3", "deepseek-r1", "qwq")):
                payload["think"] = False
            resp = self._client.post(f"{self.config.api_base}/api/chat", json=payload)
            if resp.status_code == 400 and "think" in payload:
                payload.pop("think", None)
                resp = self._client.post(f"{self.config.api_base}/api/chat", json=payload)
            resp.raise_for_status()
            raw = resp.json()["message"]["content"]
            return self._parse_json(raw)

        raise ValueError(f"Unsupported LLM judge provider: {self.config.provider}")

    @staticmethod
    def _parse_json(raw: str) -> Dict[str, Any]:
        cleaned = THINK_TAG_RE.sub("", raw or "").strip()
        # Strip markdown fences if present
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            m = JSON_BLOCK_RE.search(cleaned)
            if not m:
                raise ValueError(f"No JSON object found in judge output: {cleaned[:160]}")
            return json.loads(m.group(0))

    @staticmethod
    def _compute_average_precision(relevances: Sequence[int]) -> float:
        """Exact RAGAS Context Precision (Average Precision AP@K) over binary chunk relevance list."""
        rels = [1 if int(r) > 0 else 0 for r in relevances]
        total_rel = sum(rels)
        if total_rel == 0:
            return 0.0
        cum_rel = 0
        ap_sum = 0.0
        for rank_k, is_rel in enumerate(rels, 1):
            if is_rel:
                cum_rel += 1
                ap_sum += cum_rel / rank_k
        return round(ap_sum / total_rel, 4)

    def evaluate_item(
        self,
        query: str,
        answer: str,
        contexts: Sequence[Dict[str, Any]],
        temporal_intent: str = "none",
        reference_answer: str = "",
        expected_keywords: Optional[Sequence[str]] = None,
        forbidden_keywords: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """
        Evaluates one QA item with claim-decomposition Faithfulness, Answer Relevancy,
        exact AP@K Context Precision, and Temporal Correctness.
        """
        if self.config.provider == "deterministic_smoke":
            return self._deterministic_smoke_evaluate(
                query=query,
                answer=answer,
                contexts=contexts,
                temporal_intent=temporal_intent,
                expected_keywords=expected_keywords or [],
                forbidden_keywords=forbidden_keywords or [],
            )

        ctx_lines = []
        for idx, c in enumerate(contexts[:6], 1):
            title = c.get("doc_title", f"Doc-{idx}")
            dt = c.get("created_at", "unknown")
            status = c.get("version_status", "active")
            body = str(c.get("parent_content") or c.get("content") or c.get("child_content") or "")[:900]
            ctx_lines.append(f"[Context {idx}] Title: {title} | Date: {dt} | Status: {status}\n{body}")
        ctx_block = "\n\n".join(ctx_lines) if ctx_lines else "(No contexts retrieved)"

        sys_prompt = (
            "You are a strict, impartial academic RAG evaluation judge for an Information Retrieval journal. "
            "Follow the exact claim-decomposition protocol and output ONLY a single valid JSON object with NO markdown fences.\n"
            "Required JSON schema:\n"
            "{\n"
            '  "claims": [{"claim": "atomic factual statement", "verdict": "SUPPORTED|CONTRADICTED|UNSUPPORTED"}],\n'
            '  "answer_relevancy": 0.0 to 1.0,\n'
            '  "context_relevance_flags": [1 or 0 for each context in order 1..K],\n'
            '  "temporal_correctness": 0.0 to 1.0,\n'
            '  "rationale": "concise justification (<=40 words)"\n'
            "}\n"
            "Scoring rules:\n"
            "1. Decompose the system answer into atomic factual claims (up to 10 claims). Mark SUPPORTED only if directly entailed by the retrieved contexts.\n"
            "2. Answer Relevancy: 1.0 if directly & completely answers query; 0.5 if partial; 0.0 if off-topic or wrong refusal.\n"
            "3. Context Relevance Flags: 1 if the context contains evidence directly useful to answer the query, else 0.\n"
            "4. Temporal Correctness: For 'latest' intent, 1.0 ONLY if active/newest fact is stated as current and obsolete values are not asserted as current. "
            "For 'historical' intent, 1.0 ONLY if the asked historical period is accurately reported without being overwritten by newer configs. "
            "For 'diachronic' intent, 1.0 ONLY if multi-period evolution is accurately compared. For 'none', 1.0 if no temporal errors."
        )

        ref_line = f"\nReference Answer (for temporal/factual calibration):\n{reference_answer}\n" if reference_answer else ""
        user_prompt = (
            f"Query: {query}\n"
            f"Temporal Intent: {temporal_intent}\n"
            f"{ref_line}\n"
            f"Retrieved Contexts ({len(ctx_lines)} total):\n{ctx_block}\n\n"
            f"System Answer:\n{answer}\n"
        )

        try:
            parsed = self._call_json(sys_prompt, user_prompt, max_tokens=800)
            claims = parsed.get("claims", [])
            if not isinstance(claims, list):
                claims = []

            supported_cnt = 0
            contradicted_cnt = 0
            valid_claims = 0
            for cl in claims:
                if not isinstance(cl, dict):
                    continue
                verdict = str(cl.get("verdict", "")).upper().strip()
                if verdict in ("SUPPORTED", "CONTRADICTED", "UNSUPPORTED"):
                    valid_claims += 1
                    if verdict == "SUPPORTED":
                        supported_cnt += 1
                    elif verdict == "CONTRADICTED":
                        contradicted_cnt += 1

            # If answer has factual content but judge extracted 0 valid claims, mark invalid instead of fake 0.9
            if valid_claims == 0:
                if not (answer or "").strip():
                    faithfulness = 0.0
                else:
                    return {
                        "valid": False,
                        "judge": self.config.label,
                        "error": "empty_claim_decomposition",
                        "faithfulness": None,
                        "answer_relevancy": None,
                        "context_precision": None,
                        "temporal_correctness": None,
                    }
            else:
                faithfulness = round(supported_cnt / valid_claims, 4)

            ans_rel = round(min(1.0, max(0.0, float(parsed["answer_relevancy"]))), 4)
            temp_corr = round(min(1.0, max(0.0, float(parsed["temporal_correctness"]))), 4)

            raw_flags = parsed.get("context_relevance_flags", [])
            if isinstance(raw_flags, list) and len(raw_flags) > 0:
                ctx_prec = self._compute_average_precision(raw_flags[: len(contexts)])
            else:
                ctx_prec = 0.0

            return {
                "valid": True,
                "judge": self.config.label,
                "judge_family": self.config.family,
                "faithfulness": faithfulness,
                "answer_relevancy": ans_rel,
                "context_precision": ctx_prec,
                "temporal_correctness": temp_corr,
                "n_claims": valid_claims,
                "n_supported_claims": supported_cnt,
                "n_contradicted_claims": contradicted_cnt,
                "context_relevance_flags": [1 if int(x) > 0 else 0 for x in raw_flags[: len(contexts)]]
                if isinstance(raw_flags, list)
                else [],
                "rationale": str(parsed.get("rationale", ""))[:180],
            }
        except Exception as exc:
            # STRICT INTEGRITY: NEVER silently return 0.9 fallback!
            return {
                "valid": False,
                "judge": self.config.label,
                "judge_family": self.config.family,
                "error": f"{type(exc).__name__}: {str(exc)[:140]}",
                "faithfulness": None,
                "answer_relevancy": None,
                "context_precision": None,
                "temporal_correctness": None,
            }

    def _deterministic_smoke_evaluate(
        self,
        query: str,
        answer: str,
        contexts: Sequence[Dict[str, Any]],
        temporal_intent: str,
        expected_keywords: Sequence[str],
        forbidden_keywords: Sequence[str],
    ) -> Dict[str, Any]:
        """
        Explicit offline deterministic rubric for smoke testing ONLY (clearly tagged as
        `provider='deterministic_smoke'` so it is NEVER confused with real LLM judge scores).
        """
        sentences = _split_factual_sentences(answer)
        ctx_texts = [
            str(c.get("parent_content") or c.get("content") or c.get("child_content") or "")
            for c in contexts[:6]
        ]
        ctx_joined = "\n".join(ctx_texts).lower()
        ctx_tokens = _extract_content_tokens(ctx_joined)

        supported = 0
        for s in sentences:
            s_toks = _extract_content_tokens(s)
            if not s_toks:
                continue
            ov = sum(1 for t in s_toks if t in ctx_tokens or t in ctx_joined) / len(s_toks)
            if ov >= 0.30:
                supported += 1
        faith = round(supported / len(sentences), 4) if sentences else 0.0

        q_toks = _extract_content_tokens(query)
        ans_low = (answer or "").lower()
        ans_toks = _extract_content_tokens(answer)
        q_ov = (
            sum(1 for t in q_toks if t in ans_toks or t in ans_low) / len(q_toks)
            if q_toks
            else 0.0
        )
        kw_res = evaluate_temporal_answer_accuracy(
            answer=answer,
            expected_keywords=expected_keywords,
            forbidden_keywords=forbidden_keywords,
            temporal_intent=temporal_intent if temporal_intent != "none" else "latest",
        )
        ans_rel = round(min(1.0, 0.5 * q_ov + 0.5 * kw_res["expected_kw_recall"]), 4)

        flags: List[int] = []
        for ct in ctx_texts:
            ct_low = ct.lower()
            has_kw = any(str(k).lower() in ct_low for k in expected_keywords) if expected_keywords else False
            ct_toks = _extract_content_tokens(ct)
            q_match = (sum(1 for t in q_toks if t in ct_toks) / len(q_toks)) if q_toks else 0.0
            flags.append(1 if (has_kw or q_match >= 0.25) else 0)
        ctx_prec = self._compute_average_precision(flags)

        temp_corr = 1.0 if kw_res["temporal_answer_correct"] else (
            0.0 if kw_res["forbidden_asserted_as_truth"] else round(0.5 * kw_res["expected_kw_recall"], 4)
        )

        return {
            "valid": True,
            "judge": self.config.label,
            "judge_family": "deterministic_smoke",
            "faithfulness": faith,
            "answer_relevancy": ans_rel,
            "context_precision": ctx_prec,
            "temporal_correctness": temp_corr,
            "n_claims": len(sentences),
            "n_supported_claims": supported,
            "n_contradicted_claims": 0,
            "context_relevance_flags": flags,
            "rationale": "deterministic_smoke_rubric_only",
        }


class HeterogeneousJudge:
    """
    Coordinates single or dual heterogeneous external judges (e.g. GPT-4o + DeepSeek-R1)
    with cross-family enforcement and inter-judge consensus diagnostics.
    """

    def __init__(
        self,
        backends: Sequence[JudgeBackendConfig],
        generator_model: str = "",
        disagreement_threshold: float = 0.25,
    ) -> None:
        if not backends:
            raise ValueError("HeterogeneousJudge requires at least one JudgeBackendConfig.")
        self.configs = list(backends)
        self.clients = [SingleJudgeClient(c) for c in self.configs]
        self.generator_model = generator_model
        self.generator_family = _infer_model_family(generator_model) if generator_model else ""
        self.disagreement_threshold = disagreement_threshold

        # Check cross-family heterogeneity
        self.same_family_warning = False
        if self.generator_family:
            for c in self.configs:
                if c.provider != "deterministic_smoke" and c.family == self.generator_family:
                    self.same_family_warning = True

    @classmethod
    def from_env(
        cls,
        generator_model: str = "",
        allow_smoke_fallback: bool = False,
        ollama_fallback_model: Optional[str] = None,
    ) -> "HeterogeneousJudge":
        """
        Builds judge configuration from standard environment variables:
          Primary external API:   JUDGE_API_BASE, JUDGE_API_KEY, JUDGE_MODEL
          Secondary external API: JUDGE_SECONDARY_API_BASE, JUDGE_SECONDARY_API_KEY, JUDGE_SECONDARY_MODEL
          Ollama fallback:        JUDGE_OLLAMA_URL, JUDGE_OLLAMA_MODEL
        """
        backends: List[JudgeBackendConfig] = []

        api_base = os.environ.get("JUDGE_API_BASE", "").strip()
        api_key = os.environ.get("JUDGE_API_KEY", "").strip()
        model = os.environ.get("JUDGE_MODEL", "").strip()
        if api_base and model:
            backends.append(
                JudgeBackendConfig(
                    provider="openai_compat",
                    model=model,
                    api_base=api_base,
                    api_key=api_key,
                    label=f"external_primary:{model}",
                )
            )

        sec_base = os.environ.get("JUDGE_SECONDARY_API_BASE", "").strip()
        sec_key = os.environ.get("JUDGE_SECONDARY_API_KEY", "").strip()
        sec_model = os.environ.get("JUDGE_SECONDARY_MODEL", "").strip()
        if sec_base and sec_model:
            backends.append(
                JudgeBackendConfig(
                    provider="openai_compat",
                    model=sec_model,
                    api_base=sec_base,
                    api_key=sec_key,
                    label=f"external_secondary:{sec_model}",
                )
            )

        if not backends:
            ol_url = os.environ.get("JUDGE_OLLAMA_URL", "http://127.0.0.1:11434").strip()
            ol_model = os.environ.get("JUDGE_OLLAMA_MODEL", "").strip() or (ollama_fallback_model or "")
            if ol_model:
                backends.append(
                    JudgeBackendConfig(
                        provider="ollama",
                        model=ol_model,
                        api_base=ol_url,
                        label=f"ollama_cross_family:{ol_model}",
                    )
                )

        if not backends:
            if allow_smoke_fallback:
                backends.append(
                    JudgeBackendConfig(
                        provider="deterministic_smoke",
                        model="deterministic_rubric_v1",
                        label="deterministic_smoke",
                    )
                )
            else:
                raise RuntimeError(
                    "No external or Ollama judge configured. Set JUDGE_API_BASE + JUDGE_API_KEY + JUDGE_MODEL "
                    "(or JUDGE_OLLAMA_MODEL), or pass allow_smoke_fallback=True for local smoke tests."
                )

        return cls(backends=backends, generator_model=generator_model)

    @property
    def is_dual_consensus(self) -> bool:
        return len(self.clients) >= 2

    def metadata(self) -> Dict[str, Any]:
        return {
            "mode": "dual_consensus" if self.is_dual_consensus else "single_heterogeneous",
            "judges": [
                {"label": c.label, "provider": c.provider, "model": c.model, "family": c.family}
                for c in self.configs
            ],
            "generator_model": self.generator_model,
            "generator_family": self.generator_family,
            "same_family_warning": self.same_family_warning,
        }

    def evaluate_item(
        self,
        query: str,
        answer: str,
        contexts: Sequence[Dict[str, Any]],
        temporal_intent: str = "none",
        reference_answer: str = "",
        expected_keywords: Optional[Sequence[str]] = None,
        forbidden_keywords: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        per_judge: List[Dict[str, Any]] = []
        for client in self.clients:
            res = client.evaluate_item(
                query=query,
                answer=answer,
                contexts=contexts,
                temporal_intent=temporal_intent,
                reference_answer=reference_answer,
                expected_keywords=expected_keywords,
                forbidden_keywords=forbidden_keywords,
            )
            per_judge.append(res)

        valid_res = [r for r in per_judge if r.get("valid")]
        if not valid_res:
            return {
                "valid": False,
                "faithfulness": None,
                "answer_relevancy": None,
                "context_precision": None,
                "temporal_correctness": None,
                "needs_adjudication": True,
                "per_judge": per_judge,
            }

        dims = ("faithfulness", "answer_relevancy", "context_precision", "temporal_correctness")
        consensus: Dict[str, Any] = {
            "valid": True,
            "n_valid_judges": len(valid_res),
            "per_judge": per_judge,
        }
        max_spread = 0.0
        for dim in dims:
            vals = [float(r[dim]) for r in valid_res if r.get(dim) is not None]
            consensus[dim] = round(float(np.mean(vals)), 4) if vals else None
            if len(vals) >= 2:
                spread = max(vals) - min(vals)
                max_spread = max(max_spread, spread)

        consensus["max_inter_judge_spread"] = round(max_spread, 4)
        consensus["needs_adjudication"] = bool(len(valid_res) >= 2 and max_spread > self.disagreement_threshold)
        return consensus

    @staticmethod
    def aggregate_judgments(judgments: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        valid = [j for j in judgments if j.get("valid")]
        invalid = [j for j in judgments if not j.get("valid")]
        dims = ("faithfulness", "answer_relevancy", "context_precision", "temporal_correctness")
        summary: Dict[str, Any] = {
            "n_total": len(judgments),
            "n_valid": len(valid),
            "n_failed": len(invalid),
            "needs_adjudication_count": sum(1 for j in valid if j.get("needs_adjudication")),
        }
        for dim in dims:
            vals = [float(j[dim]) for j in valid if j.get(dim) is not None]
            if vals:
                arr = np.asarray(vals, dtype=np.float64)
                summary[f"{dim}_mean"] = round(float(np.mean(arr)), 4)
                summary[f"{dim}_std"] = round(float(np.std(arr, ddof=1 if arr.size > 1 else 0)), 4)
            else:
                summary[f"{dim}_mean"] = None
                summary[f"{dim}_std"] = None

        spreads = [float(j["max_inter_judge_spread"]) for j in valid if "max_inter_judge_spread" in j]
        if spreads:
            summary["inter_judge_mean_spread"] = round(float(np.mean(spreads)), 4)
        return summary
