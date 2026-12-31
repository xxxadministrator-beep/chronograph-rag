from __future__ import annotations

from collections import OrderedDict
import hashlib
import os
from typing import Dict, List, Optional
import httpx
import numpy as np


class BaseEmbedder:
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError

    def embed_query(self, text: str) -> List[float]:
        return self.embed_texts([text])[0]


class OllamaEmbedder(BaseEmbedder):
    """Real 1024-dim BAAI/BGE-M3 Embedder via local Ollama with built-in LRU Embedding Cache."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "bge-m3",
        cache_size: int = 2048,
        batch_size: int = 16,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.batch_size = batch_size
        self.cache_size = cache_size
        self._cache: OrderedDict[str, List[float]] = OrderedDict()
        self.cache_hits = 0
        self.api_calls = 0
        self._client = httpx.Client(timeout=60.0)

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _get_cached(self, key: str) -> Optional[List[float]]:
        if key in self._cache:
            self._cache.move_to_end(key)
            self.cache_hits += 1
            return self._cache[key]
        return None

    def _set_cached(self, key: str, vec: List[float]) -> None:
        self._cache[key] = vec
        self._cache.move_to_end(key)
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []

        results: List[Optional[List[float]]] = [None] * len(texts)
        missing_indices: List[int] = []
        missing_texts: List[str] = []
        missing_keys: List[str] = []

        for idx, t in enumerate(texts):
            clean_t = t.strip() or " "
            k = self._hash(clean_t)
            cached = self._get_cached(k)
            if cached is not None:
                results[idx] = cached
            else:
                missing_indices.append(idx)
                missing_texts.append(clean_t)
                missing_keys.append(k)

        for start in range(0, len(missing_texts), self.batch_size):
            batch = missing_texts[start : start + self.batch_size]
            self.api_calls += len(batch)
            resp = self._client.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": batch},
            )
            resp.raise_for_status()
            embeddings = resp.json()["embeddings"]
            for offset, vec in enumerate(embeddings):
                orig_idx = missing_indices[start + offset]
                key = missing_keys[start + offset]
                norm = float(np.linalg.norm(vec))
                if norm > 0:
                    vec = (np.asarray(vec, dtype=np.float32) / norm).tolist()
                self._set_cached(key, vec)
                results[orig_idx] = vec

        return [r for r in results if r is not None]

    def stats(self) -> Dict[str, int]:
        return {
            "cached_vectors": len(self._cache),
            "embed_cache_hits": self.cache_hits,
            "embed_api_calls": self.api_calls,
        }


class OpenAICompatEmbedder(BaseEmbedder):
    """OpenAI-compatible /v1/embeddings adapter (SiliconFlow, DashScope, OpenAI, etc.)."""

    def __init__(self, api_base: str, api_key: str, model: str) -> None:
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self._client = httpx.Client(timeout=60.0)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        resp = self._client.post(
            f"{self.api_base}/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "input": texts},
        )
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in data]


def create_embedder(cfg: dict) -> BaseEmbedder:
    m_cfg = cfg["models"]
    provider = m_cfg.get("embedding_provider", "ollama")
    if provider == "openai_compat":
        api_base = os.environ.get("EMBED_API_BASE", "https://api.siliconflow.cn/v1")
        api_key = os.environ.get("EMBED_API_KEY", "")
        return OpenAICompatEmbedder(api_base, api_key, m_cfg["embedding_model"])
    return OllamaEmbedder(
        base_url=m_cfg.get("ollama_base_url", "http://127.0.0.1:11434"),
        model=m_cfg.get("embedding_model", "bge-m3"),
    )
