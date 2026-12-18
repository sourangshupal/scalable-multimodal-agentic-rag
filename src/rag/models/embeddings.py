from __future__ import annotations

import hashlib
import math
import re
import time
from collections import Counter

import httpx
import numpy as np

from rag.domain.ports import SparseVec

_TOKEN_RE = re.compile(r"[a-z]+|[0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _feature_seed(feature: str) -> int:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % (2**32)


class FixtureDenseEncoder:
    """Deterministic hashed bag-of-features pseudo-embedding for offline/fixture mode.

    This is NOT a semantic embedding model; it only provides stable, testable ranking behaviour
    without downloading or invoking a real encoder.
    """

    def __init__(self, dimension: int, model_fp: str) -> None:
        self.dimension = dimension
        self.model_fp = model_fp
        self._cache: dict[str, np.ndarray] = {}

    def _feature_vector(self, feature: str) -> np.ndarray:
        cached = self._cache.get(feature)
        if cached is None:
            rng = np.random.default_rng(_feature_seed(feature))
            cached = rng.standard_normal(self.dimension).astype(np.float32)
            self._cache[feature] = cached
        return cached

    def _encode(self, text: str) -> list[float]:
        tokens = tokenize(text)
        counts: Counter[str] = Counter(tokens)
        for a, b in zip(tokens, tokens[1:], strict=False):
            counts[f"{a}\u241f{b}"] += 1
        vector = np.zeros(self.dimension, dtype=np.float32)
        for feature, count in counts.items():
            vector += (1.0 + math.log(count)) * self._feature_vector(feature)
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        return vector.tolist()

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def encode_query(self, text: str) -> list[float]:
        return self._encode(text)


class FixtureSparseEncoder:
    """Deterministic hashed term-frequency sparse encoder for offline/fixture mode."""

    def __init__(self, model_fp: str) -> None:
        self.model_fp = model_fp

    @staticmethod
    def _encode(text: str) -> SparseVec:
        counts = Counter(tokenize(text))
        acc: dict[int, float] = {}
        for token, count in counts.items():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
            idx = int.from_bytes(digest, "little") % 2_147_483_647
            acc[idx] = acc.get(idx, 0.0) + (1.0 + math.log(count))
        indices = sorted(acc)
        return SparseVec(indices=indices, values=[acc[i] for i in indices])

    def encode_documents(self, texts: list[str]) -> list[SparseVec]:
        return [self._encode(t) for t in texts]

    def encode_query(self, text: str) -> SparseVec:
        return self._encode(text)


class FlagEmbeddingDenseEncoder:
    def __init__(self, model_id: str, model_fp: str) -> None:
        try:
            from FlagEmbedding import BGEM3FlagModel
        except ImportError as exc:
            raise RuntimeError(
                "FlagEmbedding backend requested but 'FlagEmbedding' is not installed. Install the 'models' extra."
            ) from exc
        self.model_fp = model_fp
        self._model = BGEM3FlagModel(model_id, use_fp16=False)
        probe = self._encode_documents(["probe"])
        self.dimension = len(probe[0])

    def _encode_documents(self, texts: list[str]) -> list[list[float]]:
        out = self._model.encode(texts, return_dense=True, return_sparse=False, return_colbert_vecs=False)
        return [list(map(float, vec)) for vec in out["dense_vecs"]]

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode_documents(texts)

    def encode_query(self, text: str) -> list[float]:
        return self._encode_documents([text])[0]


class _TransientEmbeddingError(Exception):
    pass


class OpenAICompatibleDenseEncoder:
    """HTTP embeddings adapter for OpenAI-compatible `/embeddings` endpoints (e.g. OpenRouter).

    Tested against the OpenRouter schema (`POST /api/v1/embeddings`, body `model`, `input`,
    `encoding_format`, optional `dimensions`). Works with `qwen/qwen3-embedding-8b` (4096-d default).
    Dimension is probed once from a real response unless explicitly configured via `dimensions`.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model_id: str,
        model_fp: str,
        dimensions: int | None = None,
        query_instruction: str = "",
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        client: httpx.Client | None = None,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is required for the openai_compatible embedding backend")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_id = model_id
        self.model_fp = model_fp
        self._dimensions = dimensions
        self._query_instruction = query_instruction or ""
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._client = client or httpx.Client(timeout=timeout_seconds)
        self._dimension: int | None = dimensions

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            vector = self._request(["dimension probe"])[0]
            self._dimension = len(vector)
        return self._dimension

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _request(self, texts: list[str]) -> list[list[float]]:
        payload: dict[str, object] = {
            "model": self.model_id,
            "input": texts,
            "encoding_format": "float",
        }
        if self._dimensions is not None:
            payload["dimensions"] = self._dimensions
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.post(f"{self.base_url}/embeddings", headers=self._headers(), json=payload)
                if response.status_code == 429 or response.status_code >= 500:
                    raise _TransientEmbeddingError(f"transient HTTP {response.status_code}")
                if response.status_code >= 400:
                    raise RuntimeError(f"embedding provider HTTP {response.status_code}: {response.text[:160]}")
                body = response.json()
                items = sorted(body.get("data") or [], key=lambda item: int(item.get("index", 0)))
                vectors = [[float(value) for value in item["embedding"]] for item in items]
                if len(vectors) != len(texts):
                    raise RuntimeError(f"embedding provider returned {len(vectors)} vectors for {len(texts)} inputs")
                if not vectors or any(not vector for vector in vectors):
                    raise RuntimeError("embedding provider returned an empty vector")
                if any(len(vector) != len(vectors[0]) for vector in vectors):
                    raise RuntimeError("embedding provider returned inconsistent vector sizes")
                if self._dimension is not None and len(vectors[0]) != self._dimension:
                    raise RuntimeError(
                        f"embedding dimension mismatch: expected {self._dimension}, got {len(vectors[0])}"
                    )
                if self._dimension is None:
                    self._dimension = len(vectors[0])
                return vectors
            except Exception as exc:  # noqa: BLE001 - provider errors are normalised below
                last_error = exc
                if not isinstance(exc, _TransientEmbeddingError):
                    break
                if attempt < self.max_retries:
                    time.sleep(min(4.0, 0.5 * (2**attempt)))
        raise RuntimeError(
            f"embedding provider failed: {type(last_error).__name__}: {str(last_error)[:180]}"
        ) from last_error

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._request(texts)

    def encode_query(self, text: str) -> list[float]:
        query = f"{self._query_instruction}{text}" if self._query_instruction else text
        return self._request([query])[0]


class FastEmbedSparseEncoder:
    def __init__(self, model_name: str, model_fp: str) -> None:
        try:
            from fastembed import SparseTextEmbedding
        except ImportError as exc:
            raise RuntimeError("fastembed backend requested but 'fastembed' is not installed. Install the 'models' extra.") from exc
        self.model_fp = model_fp
        self._model = SparseTextEmbedding(model_name=model_name or "Qdrant/bm25")

    def encode_documents(self, texts: list[str]) -> list[SparseVec]:
        return [SparseVec(indices=list(map(int, e.indices)), values=list(map(float, e.values))) for e in self._model.embed(texts)]

    def encode_query(self, text: str) -> SparseVec:
        embedding = next(iter(self._model.query_embed([text])))
        return SparseVec(indices=list(map(int, embedding.indices)), values=list(map(float, embedding.values)))
