from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, TypedDict
from uuid import UUID

from rag.domain.models import (
    AnswerDraft,
    AuthContext,
    Citation,
    Evidence,
    EvidenceGrade,
    SubQuestion,
    TokenUsage,
    ToolError,
    ToolTask,
    VerificationResult,
)
from rag.retrieval.service import Snapshot
from rag.runtime import Runtime


def merge_evidence_by_id(left: list[Evidence] | None, right: list[Evidence] | None) -> list[Evidence]:
    merged: list[Evidence] = []
    by_id: dict[UUID, int] = {}
    for evidence in (left or []) + (right or []):
        existing = by_id.get(evidence.evidence_id)
        if existing is None:
            by_id[evidence.evidence_id] = len(merged)
            merged.append(evidence)
        else:
            current = merged[existing]
            if len(evidence.text or "") > len(current.text or ""):
                merged[existing] = evidence
    return merged


def append_errors(left: list[ToolError] | None, right: list[ToolError] | None) -> list[ToolError]:
    return list(left or []) + list(right or [])


class AgentState(TypedDict, total=False):
    run_id: str
    question: str
    snapshot_id: str
    mode: str
    selected_path: str
    route: str
    plan: list[SubQuestion]
    pending_tasks: list[ToolTask]
    evidence: Annotated[list[Evidence], merge_evidence_by_id]
    subquestion_evidence: dict[str, list[str]]
    tool_results: list[dict[str, Any]]
    results_meta: dict[str, Any]
    grades: dict[str, EvidenceGrade]
    retrieval_round: int
    max_retrieval_rounds: int
    steps: int
    tool_calls: int
    token_usage: TokenUsage
    estimated_cost: float
    errors: Annotated[list[ToolError], append_errors]
    attempted_signatures: list[str]
    draft: AnswerDraft | None
    verification: VerificationResult | None
    repair_count: int
    status: str
    final_answer: str
    citations: list[Citation]
    limitations: list[str]
    correction_round: int


@dataclass
class QueryRequestSpec:
    question: str
    mode: str = "adaptive"
    document_ids: list[UUID] | None = None
    date_from: str | None = None
    date_to: str | None = None
    historical_version_ids: list[UUID] | None = None
    include_trace: bool = False


@dataclass
class AgentContext:
    runtime: Runtime
    auth: AuthContext
    retrieval: Any
    request: QueryRequestSpec
    budget: Any
    run_id: UUID
    snapshot: Snapshot | None = None
    tracer: Any = None
