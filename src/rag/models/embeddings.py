from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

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
