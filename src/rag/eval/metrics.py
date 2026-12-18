from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from typing import Any

NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "in", "on", "at", "for", "and", "or", "what",
    "which", "who", "how", "when", "where", "does", "do", "did", "that", "this", "these", "those", "it", "its",
    "as", "by", "from", "with", "there", "their", "has", "have", "had",
}


def canonical_number(match: str) -> str:
    try:
        value = Decimal(match.replace(",", ""))
    except InvalidOperation:
        return match
    text = format(value.normalize(), "f")
    return "n" + text.replace(".", "p") + "e"


def canonicalize(text: str) -> str:
    replaced = NUMBER_RE.sub(lambda m: canonical_number(m.group(0)), text or "")
    return "".join(ch for ch in replaced.lower() if ch.isalnum())


def answer_matches(reference_answer: str, answer: str, forbidden_substrings: list[str] | None = None) -> bool:
    for forbidden in forbidden_substrings or []:
        if forbidden.lower() in (answer or "").lower():
            return False
    ref_canon = canonicalize(reference_answer)
    if not ref_canon:
        return False
    return ref_canon in canonicalize(answer)


def _evidence_matches_ref(evidence_meta: dict[str, Any], ref: dict[str, Any], *, check_version: bool) -> bool:
    if evidence_meta.get("source_key") != ref.get("source_key"):
        return False
    if check_version and ref.get("version_no") is not None and evidence_meta.get("version_no") != ref.get("version_no"):
        return False
    ref_page = ref.get("page")
    if ref_page is not None and int(ref_page) not in set(evidence_meta.get("page_numbers") or []):
        return False
    return True


def retrieval_metrics(
    evidence_meta: list[dict[str, Any]],
    reference_evidence: list[dict[str, Any]],
    k: int = 8,
    *,
    check_version: bool = False,
) -> dict[str, float | None]:
    top = evidence_meta[:k]
    if not reference_evidence:
        return {
            "recall_at_8": None,
            "precision_at_8": None,
            "mrr": None,
            "ndcg_at_8": None,
        }
    matched_refs: set[int] = set()
    flags: list[int] = []
    for meta in top:
        hit = next(
            (
                index
                for index, ref in enumerate(reference_evidence)
                if index not in matched_refs and _evidence_matches_ref(meta, ref, check_version=check_version)
            ),
            None,
        )
        if hit is not None:
            matched_refs.add(hit)
            flags.append(1)
        else:
            flags.append(0)
    recall = len(matched_refs) / len(reference_evidence)
    precision = (sum(flags) / len(top)) if top else 0.0
    first = next((index + 1 for index, flag in enumerate(flags) if flag), None)
    mrr = 1.0 / first if first else 0.0
    dcg = sum(flag / math.log2(index + 2) for index, flag in enumerate(flags))
    ideal_count = min(len(reference_evidence), max(1, len(top)))
    idcg = sum(1.0 / math.log2(index + 2) for index in range(ideal_count))
    ndcg = dcg / idcg if idcg else 0.0
    return {
        "recall_at_8": recall,
        "precision_at_8": precision,
        "mrr": mrr,
        "ndcg_at_8": ndcg,
    }


def lexical_support_ratio(answer: str, evidence_texts: list[str], calc_texts: list[str]) -> float:
    answer_tokens = [tok for tok in TOKEN_RE.findall((answer or "").lower()) if tok not in STOPWORDS and len(tok) > 1]
    if not answer_tokens:
        return 0.0
    support_tokens = set()
    for text in [*evidence_texts, *calc_texts]:
        support_tokens.update(TOKEN_RE.findall((text or "").lower()))
    supported = sum(1 for tok in answer_tokens if tok in support_tokens)
    return supported / len(answer_tokens)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(math.ceil(pct * len(ordered))) - 1))
    return float(ordered[index])


def mean(values: list[float]) -> float | None:
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    return float(sum(clean) / len(clean))
