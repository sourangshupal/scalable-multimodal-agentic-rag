from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from rag.domain.models import Citation, QueryUsage


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str | None = None
    retryable: bool = False


class ErrorEnvelope(BaseModel):
    error: ErrorBody


class UploadResponse(BaseModel):
    document_id: UUID
    version_id: UUID
    job_id: UUID | None
    status: str
    exact_reuse: bool


class QueryFilters(BaseModel):
    date_from: str | None = None
    date_to: str | None = None


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    mode: Literal["baseline", "advanced", "agentic", "adaptive"] = "adaptive"
    document_ids: list[UUID] = Field(default_factory=list)
    version_ids: list[UUID] = Field(default_factory=list)
    historical: bool = False
    filters: QueryFilters = Field(default_factory=QueryFilters)
    include_trace: bool = False

    @model_validator(mode="after")
    def _validate_combinations(self) -> QueryRequest:
        if self.historical and not self.version_ids:
            raise ValueError("historical mode requires explicit version_ids")
        if self.version_ids and not self.historical:
            raise ValueError("version_ids require historical=true")
        if self.historical and self.document_ids:
            raise ValueError("document_ids are incompatible with historical version queries")
        return self


class QueryTrace(BaseModel):
    route: str | None = None
    selected_path: str | None = None
    plan: list[dict[str, Any]] = Field(default_factory=list)
    grades: dict[str, Any] = Field(default_factory=dict)
    retrieval_rounds: int = 0
    tool_calls: int = 0
    steps: int = 0
    tools: list[str] = Field(default_factory=list)
    errors: list[dict[str, Any]] = Field(default_factory=list)
    repair_count: int = 0
    correction_round: int = 0
    limitations: list[str] = Field(default_factory=list)


class QueryResponse(BaseModel):
    run_id: UUID
    status: str
    mode: str
    selected_path: str | None = None
    answer: str = ""
    citations: list[Citation] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    usage: QueryUsage = Field(default_factory=QueryUsage)
    trace_id: str | None = None
    trace: QueryTrace | None = None


class DocumentOut(BaseModel):
    document_id: UUID
    title: str
    source_key: str
    mime_type: str
    lifecycle: str
    active_version_id: UUID | None
    desired_version_id: UUID | None
    active_version_status: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str | None = None
    updated_at: str | None = None


class DocumentListOut(BaseModel):
    items: list[DocumentOut]
    next_cursor: str | None = None


class VersionOut(BaseModel):
    version_id: UUID
    document_id: UUID
    version_no: int
    status: str
    predecessor_version_id: UUID | None = None
    expected_text_points: int | None = None
    expected_visual_points: int | None = None
    visual_status: str | None = None
    failure_code: str | None = None
    created_at: str | None = None
    indexed_at: str | None = None
    activated_at: str | None = None
    superseded_at: str | None = None


class DocumentDetailOut(BaseModel):
    document: DocumentOut
    versions: list[VersionOut]


class VersionDetailOut(BaseModel):
    version: VersionOut
    manifest: dict[str, Any] | None = None


class JobOut(BaseModel):
    job_id: UUID
    document_id: UUID
    version_id: UUID
    state: str
    stage: str | None = None
    attempts: int = 0
    progress: dict[str, Any] = Field(default_factory=dict)
    counters: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] | None = None
    error_code: str | None = None
    retryable: bool = False
    created_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
