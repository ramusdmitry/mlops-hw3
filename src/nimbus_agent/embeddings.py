"""Embedding providers: local fastembed (CPU ONNX), Cloud.ru OpenAI-compatible API, and deterministic mock."""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx

from nimbus_agent.config import AgentConfig, RuntimeSettings


@dataclass
class EmbeddingBatchResult:
    vectors: list[list[float]]
    prompt_tokens: int = 0
    tokens_estimated: bool = False
    cost_rub: float = 0.0


class Embedder(ABC):
    provider_name: str
    model_name: str
    vector_size: int

    @abstractmethod
    async def embed_documents(self, texts: list[str]) -> EmbeddingBatchResult:
        raise NotImplementedError

    @abstractmethod
    async def embed_query(self, text: str) -> tuple[list[float], EmbeddingBatchResult]:
        raise NotImplementedError


class MockHashEmbedder(Embedder):
    """Deterministic zero-dependency embedder for fast unit tests."""

    def __init__(self, vector_size: int = 384) -> None:
        self.provider_name = "mock"
        self.model_name = "mock-hash-embedder-v1"
        self.vector_size = vector_size

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.vector_size
        tokens = re.findall(r"[a-zа-яё0-9_\-]+", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            # Word and character 3-gram hashing for reasonable Russian morphology matching
            grams = [tok]
            if len(tok) >= 4:
                grams.extend(tok[i : i + 4] for i in range(len(tok) - 3))
            for g in grams:
                digest = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % self.vector_size
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[idx] += sign
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    async def embed_documents(self, texts: list[str]) -> EmbeddingBatchResult:
        return EmbeddingBatchResult(
            vectors=[self._embed_one(t) for t in texts],
            prompt_tokens=sum(max(1, len(t) // 4) for t in texts),
            tokens_estimated=True,
            cost_rub=0.0,
        )

    async def embed_query(self, text: str) -> tuple[list[float], EmbeddingBatchResult]:
        res = await self.embed_documents([text])
        return res.vectors[0], res


class LocalFastEmbedder(Embedder):
    """Local CPU ONNX embedder via fastembed (default: paraphrase-multilingual-MiniLM-L12-v2)."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        vector_size: int = 384,
        cache_dir: str = ".fastembed_cache",
    ) -> None:
        self.provider_name = "local_fastembed"
        self.model_name = model_name
        self.vector_size = vector_size
        self.cache_dir = cache_dir
        self._model = None
        self._init_lock = asyncio.Lock()

    async def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        async with self._init_lock:
            if self._model is not None:
                return
            from fastembed import TextEmbedding

            def _load() -> TextEmbedding:
                return TextEmbedding(model_name=self.model_name, cache_dir=self.cache_dir)

            self._model = await asyncio.to_thread(_load)

    async def embed_documents(self, texts: list[str]) -> EmbeddingBatchResult:
        if not texts:
            return EmbeddingBatchResult(vectors=[])
        await self._ensure_loaded()
        assert self._model is not None

        def _encode() -> list[list[float]]:
            return [vec.tolist() for vec in self._model.embed(texts)]

        vectors = await asyncio.to_thread(_encode)
        est_tokens = sum(max(1, len(t) // 4) for t in texts)
        return EmbeddingBatchResult(
            vectors=vectors,
            prompt_tokens=est_tokens,
            tokens_estimated=True,
            cost_rub=0.0,
        )

    async def embed_query(self, text: str) -> tuple[list[float], EmbeddingBatchResult]:
        res = await self.embed_documents([text])
        return res.vectors[0], res


class CloudRuApiEmbedder(Embedder):
    """OpenAI-compatible embeddings API client (e.g. Cloud.ru BAAI/bge-m3 or Qwen3-Embedding)."""

    def __init__(
        self,
        api_base: str,
        api_key: str,
        model_name: str = "BAAI/bge-m3",
        vector_size: int = 1024,
        price_per_1m_tokens_rub: float = 0.61,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        self.provider_name = "openai_compatible"
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model_name = model_name
        self.vector_size = vector_size
        self.price_per_1m_tokens_rub = price_per_1m_tokens_rub
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    async def embed_documents(self, texts: list[str]) -> EmbeddingBatchResult:
        if not texts:
            return EmbeddingBatchResult(vectors=[])
        if not self.api_key:
            raise RuntimeError(
                "EMBEDDING_API_KEY (or LLM_API_KEY) is required for openai_compatible embedder"
            )
        url = f"{self.api_base}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.model_name, "input": texts}

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                    resp = await client.post(url, headers=headers, json=payload)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue
                resp.raise_for_status()
                body = resp.json()
                data = sorted(body["data"], key=lambda item: item["index"])
                vectors = [item["embedding"] for item in data]
                usage = body.get("usage") or {}
                prompt_tokens = int(usage.get("prompt_tokens") or usage.get("total_tokens") or 0)
                estimated = prompt_tokens == 0
                if estimated:
                    prompt_tokens = sum(max(1, len(t) // 4) for t in texts)
                cost = (prompt_tokens / 1_000_000.0) * self.price_per_1m_tokens_rub
                return EmbeddingBatchResult(
                    vectors=vectors,
                    prompt_tokens=prompt_tokens,
                    tokens_estimated=estimated,
                    cost_rub=round(cost, 8),
                )
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    async def embed_query(self, text: str) -> tuple[list[float], EmbeddingBatchResult]:
        res = await self.embed_documents([text])
        return res.vectors[0], res


def create_embedder(config: AgentConfig, settings: RuntimeSettings) -> Embedder:
    provider = config.embeddings.provider
    if provider == "mock":
        return MockHashEmbedder(vector_size=config.embeddings.vector_size)
    if provider == "openai_compatible":
        api_key = settings.embedding_api_key or settings.llm_api_key
        price = config.embeddings.pricing.input_per_1m_tokens
        if price == 0.0 and "bge-m3" in config.embeddings.api_model.lower():
            price = 0.61
        elif price == 0.0 and "qwen3-embedding" in config.embeddings.api_model.lower():
            price = 0.854
        return CloudRuApiEmbedder(
            api_base=config.embeddings.api_base,
            api_key=api_key,
            model_name=config.embeddings.api_model,
            vector_size=config.embeddings.api_vector_size,
            price_per_1m_tokens_rub=price,
        )
    return LocalFastEmbedder(
        model_name=config.embeddings.local_model,
        vector_size=config.embeddings.vector_size,
        cache_dir=settings.fastembed_cache_dir,
    )
