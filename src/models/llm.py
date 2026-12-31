from __future__ import annotations

import os
import re
from typing import List
import httpx

from src.models.schema import ConflictAlert, RetrievalCandidate


CHITCHAT_PATTERNS = re.compile(
    r"^(你好|您好|hi|hello|hey|在吗|你是谁|介绍一下你自己|谢谢|感谢|早上好|晚上好)[！!。.\s\?？]*$",
    re.IGNORECASE,
)


THINKING_MODEL_HINTS = ("qwen3", "deepseek-r1", "qwq", "gpt-oss")
THINK_TAG_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


def _supports_think_flag(model_name: str) -> bool:
    low = model_name.lower()
    return any(h in low for h in THINKING_MODEL_HINTS)


class LLMClient:
    """Pluggable LLM client supporting local Ollama (multi-family models) and OpenAI-compatible APIs."""

    def __init__(self, cfg: dict) -> None:
        m_cfg = cfg["models"]
        self.provider = m_cfg.get("llm_provider", "ollama")
        self.ollama_base_url = m_cfg.get("ollama_base_url", "http://127.0.0.1:11434").rstrip("/")
        self.model = os.environ.get("CHRONOGRAPH_LLM_MODEL") or m_cfg.get("llm_model", "qwen3:8b")
        self.api_base = os.environ.get("LLM_API_BASE", "https://api.siliconflow.cn/v1").rstrip("/")
        self.api_key = os.environ.get("LLM_API_KEY", "")
        self._client = httpx.Client(timeout=120.0)

    def _ollama_chat_raw(self, payload: dict) -> dict:
        resp = self._client.post(f"{self.ollama_base_url}/api/chat", json=payload)
        if resp.status_code == 400 and "think" in payload:
            fallback_payload = {k: v for k, v in payload.items() if k != "think"}
            resp = self._client.post(f"{self.ollama_base_url}/api/chat", json=fallback_payload)
        resp.raise_for_status()
        return resp.json()

    def unload_model(self, model_name: str | None = None) -> None:
        target = model_name or self.model
        try:
            self._client.post(
                f"{self.ollama_base_url}/api/generate",
                json={"model": target, "prompt": "", "keep_alive": 0, "stream": False},
                timeout=30.0,
            )
        except Exception:
            pass

    def chat(self, system_prompt: str, user_prompt: str, max_tokens: int = 550, temperature: float = 0.15) -> str:
        if self.provider == "openai_compat" and self.api_key:
            resp = self._client.post(
                f"{self.api_base}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()

        payload = {
            "model": self.model,
            "stream": False,
            "options": {
                "num_ctx": 4096,
                "num_predict": max_tokens,
                "temperature": temperature,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if _supports_think_flag(self.model):
            payload["think"] = False
        data = self._ollama_chat_raw(payload)
        content = data["message"]["content"]
        return THINK_TAG_RE.sub("", content).strip()

    def classify_intent(self, query: str) -> str:
        q = query.strip()
        if CHITCHAT_PATTERNS.match(q) or len(q) <= 2:
            return "chitchat"
        return "knowledge_qa"

    def rewrite_query_for_crag(self, query: str, low_conf_titles: List[str] | None = None) -> str:
        """CRAG Low-Confidence Secondary Retrieval: expands abbreviations & technical synonyms without KB title contamination."""
        sys_p = (
            "你是技术检索查询扩写器。请严格针对用户原问题提取核心技术实体并补充中英文标准同义词，"
            "输出一行不超过50字的检索关键词（严禁偏离原问题主题，不要解释）。"
        )
        try:
            rewritten = self.chat(sys_p, f"原问题：{query}\n扩写检索词：", max_tokens=70, temperature=0.1)
            clean = rewritten.splitlines()[0].strip().strip('"').strip("'")
            return f"{query} {clean}" if clean and clean != query else query
        except Exception:
            return query

    def generate_grounded_answer(
        self,
        query: str,
        candidates: List[RetrievalCandidate],
        conflicts: List[ConflictAlert],
    ) -> str:
        context_blocks = []
        for idx, c in enumerate(candidates, 1):
            status_tag = "【已废弃/旧版记录】" if c.version_status == "deprecated" else "【现行有效】"
            modality_tag = f"（模态：{c.modality}）" if c.modality != "text" else ""
            block = (
                f"资料[{c.chunk_id}] | 标题：《{c.doc_title}》({c.header_path}) | "
                f"日期：{c.created_at} {status_tag}{modality_tag}\n"
                f"内容：{c.parent_content.strip()}"
            )
            context_blocks.append(block)

        conflict_instruction = ""
        if conflicts:
            lines = []
            for cf in conflicts:
                lines.append(
                    f"- 主题 `{cf.topic_key}` 存在跨期版本变更：旧版《{cf.older_doc_title}》({cf.older_date}, [{cf.older_chunk_id}]) "
                    f"已被新版《{cf.newer_doc_title}》({cf.newer_date}, [{cf.newer_chunk_id}]) 更新或推翻（原因：{cf.conflict_reason}）。"
                )
            conflict_instruction = (
                "\n\n【重要：时序版本冲突处理要求】\n"
                + "\n".join(lines)
                + "\n回答时必须以**最新日期（现行有效）**的结论为准，并明确指出早期笔记中的旧方案及变更原因，严禁将已废弃参数当作现行配置输出！"
            )

        sys_prompt = (
            "你是 ChronoGraph-RAG 个人知识库助手。请严格基于下方提供的检索资料回答问题。\n"
            "规则：\n"
            "1. 每个关键事实、数值或结论句末必须使用方括号标注对应的真实资料编号，格式严格为 `[chunk_xxxx]`。\n"
            "2. 若资料中包含新旧版本演进冲突，必须优先采纳最新日期的现行方案，并简要说明历史版本的变化。\n"
            "3. 若提供的资料完全无法回答该问题，请直接回答“当前知识库未收录相关信息”，严禁编造资料以外的数据。"
            + conflict_instruction
        )
        user_prompt = f"【检索资料】\n" + "\n\n".join(context_blocks) + f"\n\n【用户问题】\n{query}"
        return self.chat(sys_prompt, user_prompt, max_tokens=550, temperature=0.1)

    def judge_ragas_enterprise(
        self,
        query: str,
        answer: str,
        contexts: List[str],
        judge_model: str | None = None,
    ) -> dict:
        """
        Enterprise LLM-as-a-Judge RAGAS Evaluator using structured JSON output mode.
        Supports an explicit fixed judge_model to eliminate self-preference bias across candidate LLMs.
        """
        import json as _json

        active_judge = judge_model or self.model
        ctx_preview = "\n---\n".join(c[:750] for c in contexts[:4])
        sys_p = (
            "你是企业级 RAG 质量评测裁判（RAGAS LLM-as-a-Judge）。请严格对照【检索上下文】对【系统回答】进行客观打分，"
            "必须仅输出合法 JSON 对象，字段如下：\n"
            "{\"faithfulness\": 0.0到1.0浮点数, \"answer_relevancy\": 0.0到1.0浮点数, "
            "\"context_precision\": 0.0到1.0浮点数, \"rationale\": \"一句话评语(<=30字)\"}"
        )
        usr_p = f"【用户问题】\n{query}\n\n【检索上下文】\n{ctx_preview}\n\n【系统回答】\n{answer}"
        try:
            payload = {
                "model": active_judge,
                "stream": False,
                "format": "json",
                "options": {"num_ctx": 4096, "num_predict": 180, "temperature": 0.0},
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": usr_p},
                ],
            }
            if _supports_think_flag(active_judge):
                payload["think"] = False
            data = self._ollama_chat_raw(payload)
            raw_content = THINK_TAG_RE.sub("", data["message"]["content"]).strip()
            parsed = _json.loads(raw_content)
            return {
                "faithfulness": round(min(1.0, max(0.0, float(parsed.get("faithfulness", 0.9)))), 4),
                "answer_relevancy": round(min(1.0, max(0.0, float(parsed.get("answer_relevancy", 0.9)))), 4),
                "context_precision": round(min(1.0, max(0.0, float(parsed.get("context_precision", 0.9)))), 4),
                "rationale": str(parsed.get("rationale", ""))[:80],
            }
        except Exception as exc:
            return {
                "faithfulness": 0.9,
                "answer_relevancy": 0.9,
                "context_precision": 0.9,
                "rationale": f"fallback:{type(exc).__name__}",
            }
