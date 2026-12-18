from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

EvidenceKind = Literal["text", "table", "figure", "visual_page", "metadata", "graph"]


class Modality(StrEnum):
    TEXT = "text"
    TABLE = "table"
    FIGURE = "figure"
    VISUAL_PAGE = "visual_page"
    METADATA = "metadata"
    GRAPH = "graph"


class VersionStatus(StrEnum):
    RECEIVED = "RECEIVED"
    PROCESSING = "PROCESSING"
    STAGED = "STAGED"
    READY = "READY"
    SUPERSEDED = "SUPERSEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class JobState(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    RETRYING = "RETRYING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class JobStage(StrEnum):
    FINGERPRINT = "fingerprint"
    PARSE = "parse"
    DEDUP = "dedup"
    CHUNK = "chunk"
    EMBED = "embed"
    INDEX = "index"
    VERIFY = "verify"
    ACTIVATE = "activate"
    CLEANUP = "cleanup"


class Lifecycle(StrEnum):
    ACTIVE = "active"
    DELETED = "deleted"


class Permission(StrEnum):
    READ = "read"
    MANAGE = "manage"


class QueryMode(StrEnum):
    BASELINE = "baseline"
    ADVANCED = "advanced"
    AGENTIC = "agentic"
    ADAPTIVE = "adaptive"


class RunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    PARTIAL = "partial"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    DEGRADED = "degraded"
    FAILED = "failed"


class ToolName(StrEnum):
    SEARCH_DOCUMENTS = "search_documents"
    SEARCH_VISUAL_CONTENT = "search_visual_content"
    SEARCH_DOCUMENT_METADATA = "search_document_metadata"
    RETRIEVE_PARENT_SECTION = "retrieve_parent_section"
    QUERY_STRUCTURED_DATA = "query_structured_data"
    COMPARE_DOCUMENT_VERSIONS = "compare_document_versions"
    CALCULATE = "calculate"
    SEARCH_KNOWLEDGE_GRAPH = "search_knowledge_graph"


class ToolErrorKind(StrEnum):
    UNAVAILABLE = "unavailable"
    TIMEOUT = "timeout"
    INVALID_INPUT = "invalid_input"
    FORBIDDEN = "forbidden"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    TRANSIENT = "transient"


class BoundingBox(BaseModel):
    left: float
    top: float
    right: float
    bottom: float
    origin: Literal["TOPLEFT", "BOTTOMLEFT"]
    units: Literal["pixels", "pdf_points"]
    page_width: float | None = None
    page_height: float | None = None
    page: int | None = None


class Evidence(BaseModel):
    model_config = ConfigDict(extra="ignore")

    evidence_id: UUID
    tenant_id: UUID
    document_id: UUID
    version_id: UUID
    kind: EvidenceKind
    title: str
    page_numbers: list[int] = Field(default_factory=list)
    section_path: list[str] = Field(default_factory=list)
    source_item_refs: list[str] = Field(default_factory=list)
    bbox: list[BoundingBox] = Field(default_factory=list)
    text: str | None = None
    artifact_id: str | None = None
    retrieval_tool: str
    rank: int | None = None
    score: float | None = None
    source_uri: str | None = None


class RetrievalRequest(BaseModel):
    query: str
    snapshot_id: UUID
    modality: Literal["text", "table", "visual", "metadata"] = "text"
    limit: int = 8
    document_ids: list[UUID] | None = None
    date_from: Any | None = None
    date_to: Any | None = None
    section: str | None = None


class AuthContext(BaseModel):
    model_config = ConfigDict(frozen=True)

    tenant_id: UUID
    principal_id: UUID
    subject: str
    role: str
    request_id: str | None = None


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float | None = None

    def add(self, other: TokenUsage) -> TokenUsage:
        cost: float | None = None
        if self.estimated_cost_usd is not None or other.estimated_cost_usd is not None:
            cost = (self.estimated_cost_usd or 0.0) + (other.estimated_cost_usd or 0.0)
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            estimated_cost_usd=cost,
        )


class SubQuestion(BaseModel):
    id: str
    question: str
    expected_kind: EvidenceKind | None = None
    dependencies: list[str] = Field(default_factory=list)


class ToolTask(BaseModel):
    id: str
    tool: ToolName
    args: dict[str, Any] = Field(default_factory=dict)
    subquestion_id: str


class ToolError(BaseModel):
    kind: ToolErrorKind
    message: str
    tool: ToolName | None = None
    task_id: str | None = None
    retryable: bool = False


class EvidenceGrade(BaseModel):
    subquestion_id: str
    status: Literal["supported", "missing", "contradictory"]
    evidence_ids: list[UUID] = Field(default_factory=list)
    missing_fact: str | None = None


class Claim(BaseModel):
    text: str
    evidence_ids: list[UUID] = Field(default_factory=list)


class AnswerDraft(BaseModel):
    claims: list[Claim] = Field(default_factory=list)
    prose: str = ""


class VerifiedClaim(BaseModel):
    text: str
    evidence_ids: list[UUID] = Field(default_factory=list)
    status: Literal["supported", "unsupported", "uncertain"]
    reason: str | None = None


class VerificationResult(BaseModel):
    claims: list[VerifiedClaim] = Field(default_factory=list)
    unsupported_count: int = 0


class Citation(BaseModel):
    label: str
    evidence_id: UUID
    document_title: str
    version_id: UUID
    page_numbers: list[int] = Field(default_factory=list)
    kind: EvidenceKind


class QueryUsage(BaseModel):
    retrieval_rounds: int = 0
    tool_calls: int = 0
    latency_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float | None = None


class QueryResult(BaseModel):
    run_id: UUID
    status: RunStatus
    mode: QueryMode
    selected_path: str | None = None
    answer: str = ""
    citations: list[Citation] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    usage: QueryUsage = Field(default_factory=QueryUsage)
    trace_id: str | None = None


class JobProgress(BaseModel):
    stage: str | None = None
    counters: dict[str, Any] = Field(default_factory=dict)
    stages: dict[str, Any] = Field(default_factory=dict)


class DocumentMetadata(BaseModel):
    source_uri: str | None = None
    publication_date: str | None = None
    license: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)
