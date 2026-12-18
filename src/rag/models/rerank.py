from __future__ import annotations

import re
import time
from collections import Counter

import httpx

_TOKEN_RE = re.compile(r"[a-z]+|[0-9]+")
_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "in", "on", "at", "for", "and", "or",
    "what", "which", "who", "how", "when", "where", "why", "does", "do", "did", "has", "have", "had", "with",
    "by", "from", "as", "that", "this", "these", "those", "it", "its", "their", "there", "can", "could",
    "should", "would", "will", "shall", "may", "might", "about", "into", "per", "please", "than", "then",
    "also", "not", "no", "yes", "if", "so", "but", "all", "any", "each", "both", "more", "most", "such",
}


def _content_tokens(text: str) -> list[str]:
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS]


class FixtureReranker:
    """Deterministic lexical-overlap reranker for offline/fixture mode."""

    def __init__(self, model_fp: str) -> None:
        self.model_fp = model_fp

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        q_tokens = Counter(_content_tokens(query))
        total = sum(q_tokens.values()) or 1
        scores: list[float] = []
        for doc in documents:
            d_tokens = Counter(_content_tokens(doc))
            overlap = sum(min(count, d_tokens.get(token, 0)) for token, count in q_tokens.items())
            score = overlap / total
            if query.strip().lower() in doc.lower():
                score += 0.05
            scores.append(float(score))
        return scores


class OpenAICompatibleReranker:
    """HTTP rerank adapter for OpenRouter-compatible `POST /rerank` endpoints (e.g. qwen/qwen3-reranker-8b)."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model_id: str,
        model_fp: str,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        client: httpx.Client | None = None,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is required for the openai_compatible rerank backend")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_id = model_id
        self.model_fp = model_fp
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._client = client or httpx.Client(timeout=timeout_seconds)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        payload: dict[str, object] = {
            "model": self.model_id,
            "query": query,
            "documents": list(documents),
            "top_n": len(documents),
        }
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.post(f"{self.base_url}/rerank", headers=self._headers(), json=payload)
                if response.status_code == 429 or response.status_code >= 500:
                    raise _TransientRerankError(f"transient HTTP {response.status_code}")
                if response.status_code >= 400:
                    raise RuntimeError(f"rerank provider HTTP {response.status_code}: {response.text[:160]}")
                body = response.json()
                results = body.get("results")
                if not isinstance(results, list) or not results:
                    raise RuntimeError("rerank provider returned no results")
                scores = [0.0] * len(documents)
                for item in results:
                    index = int(item.get("index", -1))
                    if 0 <= index < len(documents):
                        scores[index] = float(item.get("relevance_score", 0.0))
                return scores
            except Exception as exc:  # noqa: BLE001 - provider errors are normalised below
                last_error = exc
                if not isinstance(exc, _TransientRerankError):
                    break
                if attempt < self.max_retries:
                    time.sleep(min(4.0, 0.5 * (2**attempt)))
        raise RuntimeError(f"rerank provider failed: {type(last_error).__name__}: {str(last_error)[:180]}") from last_error


class _TransientRerankError(Exception):
    pass


class FlagEmbeddingReranker:
    def __init__(self, model_id: str, model_fp: str) -> None:
        try:
            from FlagEmbedding import FlagReranker
        except ImportError as exc:
            raise RuntimeError(
                "FlagEmbedding reranker requested but 'FlagEmbedding' is not installed. Install the 'models' extra."
            ) from exc
        self.model_fp = model_fp
        self._model = FlagReranker(model_id, use_fp16=False)

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        return [float(score) for score in self._model.compute_score([[query, doc] for doc in documents])]
