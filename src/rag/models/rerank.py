from __future__ import annotations

import re
from collections import Counter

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
