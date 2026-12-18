from __future__ import annotations

import unicodedata


def normalize_for_similarity(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def normalize_for_content_hash(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def word_shingles(text: str, k: int) -> list[str]:
    tokens = normalize_for_similarity(text).split()
    if not tokens:
        return []
    if len(tokens) < k:
        return [" ".join(tokens)]
    return [" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)]
