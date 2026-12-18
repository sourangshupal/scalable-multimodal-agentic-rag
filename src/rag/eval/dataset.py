from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GoldenItem:
    id: str
    category: str
    question: str
    reference_answer: str | None
    reference_evidence: list[dict[str, Any]] = field(default_factory=list)
    expected_tools: list[str] = field(default_factory=list)
    answerable: bool = True
    fixture: str = "synthetic"
    split: str = "test"
    historical: bool = False
    forbidden_substrings: list[str] = field(default_factory=list)


def load_dataset(path: str | Path) -> list[GoldenItem]:
    items: list[GoldenItem] = []
    seen: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if "id" not in raw or "question" not in raw or "answerable" not in raw:
                raise ValueError(f"Missing required fields at {path}:{line_no}")
            if raw["id"] in seen:
                raise ValueError(f"Duplicate item id {raw['id']} at {path}:{line_no}")
            seen.add(raw["id"])
            items.append(
                GoldenItem(
                    id=str(raw["id"]),
                    category=str(raw.get("category", "uncategorised")),
                    question=str(raw["question"]),
                    reference_answer=raw.get("reference_answer"),
                    reference_evidence=list(raw.get("reference_evidence") or []),
                    expected_tools=list(raw.get("expected_tools") or []),
                    answerable=bool(raw["answerable"]),
                    fixture=str(raw.get("fixture", "synthetic")),
                    split=str(raw.get("split", "test")),
                    historical=bool(raw.get("historical", False)),
                    forbidden_substrings=[str(s) for s in (raw.get("forbidden_substrings") or [])],
                )
            )
    if not items:
        raise ValueError(f"Dataset {path} contains no items")
    return items
