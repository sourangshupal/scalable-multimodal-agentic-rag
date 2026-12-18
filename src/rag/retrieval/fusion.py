from __future__ import annotations

from collections.abc import Iterable
from uuid import UUID

RRF_K_DEFAULT = 60


def rrf_fuse(ranked_lists: Iterable[list[UUID]], *, k: int = RRF_K_DEFAULT) -> list[tuple[UUID, float]]:
    """Reciprocal rank fusion with deterministic tie-break on point id."""
    scores: dict[UUID, float] = {}
    for ranked in ranked_lists:
        for rank, point_id in enumerate(ranked, start=1):
            scores[point_id] = scores.get(point_id, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], str(item[0])))
    return ordered
