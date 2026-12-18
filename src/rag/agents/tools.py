from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field
from pydantic import ValidationError as PydanticValidationError

from rag.agents.state import AgentContext
from rag.domain.errors import ForbiddenError, RagError, UnavailableError
from rag.domain.models import Evidence, ToolError, ToolErrorKind, ToolName, ToolTask
from rag.retrieval.table import TableQueryError


class ToolInputError(Exception):
    pass


@dataclass
class ToolOutcome:
    task_id: str
    tool: ToolName
    subquestion_id: str
    evidences: list[Evidence] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)
    error: ToolError | None = None


class SearchDocumentsArgs(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    mode: Literal["dense", "hybrid"] = "hybrid"
    limit: int = Field(default=8, ge=1, le=25)
    document_ids: list[UUID] | None = None
    date_from: str | None = None
    date_to: str | None = None
    section: str | None = None


class SearchVisualArgs(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    limit: int = Field(default=5, ge=1, le=10)
    document_ids: list[UUID] | None = None
    date_from: str | None = None
    date_to: str | None = None


class SearchMetadataArgs(BaseModel):
    title_contains: str | None = None
    mime_type: str | None = None
    document_ids: list[UUID] | None = None
    date_from: str | None = None
    date_to: str | None = None
    limit: int = Field(default=10, ge=1, le=25)


class ParentSectionArgs(BaseModel):
    evidence_id: UUID
    max_tokens: int = Field(default=1200, ge=100, le=4000)


class StructuredDataArgs(BaseModel):
    table_evidence_id: UUID | None = None
    table_ref: str | None = None
    select_columns: list[str] | None = None
    row_filters: dict[str, str] | None = None
    operation: Literal["extract", "sum", "average", "min", "max", "count", "difference", "percent_change"] = "extract"
    operand_column: str | None = None
    second_operand_column: str | None = None


class CompareVersionsArgs(BaseModel):
    document_id: UUID
    version_a: UUID
    version_b: UUID


class CalculateArgs(BaseModel):
    operation: Literal["add", "subtract", "multiply", "divide"]
    operands: list[str] = Field(min_length=2, max_length=10)
    unit: str | None = None


def _failure(task: ToolTask, kind: ToolErrorKind, message: str, *, retryable: bool = False) -> ToolOutcome:
    return ToolOutcome(
        task_id=task.id,
        tool=task.tool,
        subquestion_id=task.subquestion_id,
        error=ToolError(kind=kind, message=message, tool=task.tool, task_id=task.id, retryable=retryable),
    )


def _calculate(args: CalculateArgs) -> tuple[str, str]:
    values: list[Decimal] = []
    for operand in args.operands:
        try:
            values.append(Decimal(operand.replace(",", "")))
        except InvalidOperation:
            raise ToolInputError(f"Invalid numeric operand: {operand!r}") from None
    if args.operation in ("subtract", "divide") and len(values) != 2:
        raise ToolInputError(f"Operation '{args.operation}' requires exactly 2 operands")
    if args.operation == "add":
        computed = sum(values[1:], values[0])
    elif args.operation == "multiply":
        computed = values[0]
        for value in values[1:]:
            computed *= value
    elif args.operation == "subtract":
        computed = values[0] - values[1]
    else:
        if values[1] == 0:
            raise ToolInputError("Division by zero")
        computed = values[0] / values[1]
    text = format(computed, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if not text:
        text = "0"
    if args.unit:
        text = f"{text} {args.unit}"
    return text, str(computed)


def execute_tool_blocking(ctx: AgentContext, task: ToolTask) -> ToolOutcome:
    settings = ctx.runtime.settings
    retrieval = ctx.retrieval
    snapshot = ctx.snapshot
    auth = ctx.auth
    request = ctx.request
    if snapshot is None:
        return _failure(task, ToolErrorKind.UNAVAILABLE, "No authorized snapshot is available")
    try:
        if task.tool == ToolName.SEARCH_DOCUMENTS:
            search_args = SearchDocumentsArgs.model_validate(task.args)
            with ctx.runtime.session_factory() as session:
                document_ids = (
                    search_args.document_ids if search_args.document_ids is not None else request.document_ids
                )
                date_from = search_args.date_from or request.date_from
                date_to = search_args.date_to or request.date_to
                if search_args.mode == "dense":
                    evidences = retrieval.dense_search(
                        session,
                        auth,
                        snapshot,
                        search_args.query,
                        limit=search_args.limit,
                        document_ids=document_ids,
                        date_from=date_from,
                        date_to=date_to,
                        section=search_args.section,
                    )
                    meta: dict[str, Any] = {"mode": "dense", "retrieved": len(evidences)}
                    if search_args.section:
                        meta["section_note"] = "section filter applied in service"
                else:
                    evidences, meta = retrieval.full_text_search(
                        session,
                        auth,
                        snapshot,
                        search_args.query,
                        limit=search_args.limit,
                        document_ids=document_ids,
                        date_from=date_from,
                        date_to=date_to,
                        section=search_args.section,
                        expand_parents=True,
                        rerank=True,
                    )
                    meta = dict(meta)
                    meta["mode"] = "hybrid"
            return ToolOutcome(task.id, task.tool, task.subquestion_id, evidences=evidences, data={"meta": meta})

        if task.tool == ToolName.SEARCH_VISUAL_CONTENT:
            if not settings.visual_enabled:
                return _failure(task, ToolErrorKind.UNAVAILABLE, "Visual retrieval is disabled")
            visual_args = SearchVisualArgs.model_validate(task.args)
            with ctx.runtime.session_factory() as session:
                evidences = retrieval.visual_search(
                    session,
                    auth,
                    snapshot,
                    visual_args.query,
                    limit=visual_args.limit,
                    document_ids=visual_args.document_ids
                    if visual_args.document_ids is not None
                    else request.document_ids,
                    date_from=visual_args.date_from or request.date_from,
                    date_to=visual_args.date_to or request.date_to,
                )
            return ToolOutcome(
                task.id, task.tool, task.subquestion_id, evidences=evidences, data={"meta": {"retrieved": len(evidences)}}
            )

        if task.tool == ToolName.SEARCH_DOCUMENT_METADATA:
            metadata_args = SearchMetadataArgs.model_validate(task.args)
            with ctx.runtime.session_factory() as session:
                evidences = retrieval.metadata_search(
                    session,
                    auth,
                    snapshot,
                    title_contains=metadata_args.title_contains,
                    mime_type=metadata_args.mime_type,
                    document_ids=metadata_args.document_ids
                    if metadata_args.document_ids is not None
                    else request.document_ids,
                    date_from=metadata_args.date_from or request.date_from,
                    date_to=metadata_args.date_to or request.date_to,
                    limit=metadata_args.limit,
                )
            return ToolOutcome(
                task.id, task.tool, task.subquestion_id, evidences=evidences, data={"meta": {"retrieved": len(evidences)}}
            )

        if task.tool == ToolName.RETRIEVE_PARENT_SECTION:
            parent_args = ParentSectionArgs.model_validate(task.args)
            with ctx.runtime.session_factory() as session:
                evidence = retrieval.parent_section(
                    session, auth, snapshot, parent_args.evidence_id, max_tokens=parent_args.max_tokens
                )
            return ToolOutcome(
                task.id, task.tool, task.subquestion_id, evidences=[evidence], data={"meta": {"expanded": True}}
            )

        if task.tool == ToolName.QUERY_STRUCTURED_DATA:
            structured_args = StructuredDataArgs.model_validate(task.args)
            with ctx.runtime.session_factory() as session:
                evidence, result = retrieval.structured_query(
                    session,
                    auth,
                    snapshot,
                    table_evidence_id=structured_args.table_evidence_id,
                    table_ref=structured_args.table_ref,
                    select_columns=structured_args.select_columns,
                    row_filters=structured_args.row_filters,
                    operation=structured_args.operation,
                    operand_column=structured_args.operand_column,
                    second_operand_column=structured_args.second_operand_column,
                )
            structured_data: dict[str, Any] = {
                "operation": result.operation,
                "value": result.value,
                "unit": result.unit,
                "rows": result.rows,
                "inputs": result.inputs,
            }
            if result.extra:
                structured_data.update(result.extra)
            return ToolOutcome(task.id, task.tool, task.subquestion_id, evidences=[evidence], data=structured_data)

        if task.tool == ToolName.COMPARE_DOCUMENT_VERSIONS:
            compare_args = CompareVersionsArgs.model_validate(task.args)
            with ctx.runtime.session_factory() as session:
                evidence, diff = retrieval.compare_versions(
                    session,
                    auth,
                    snapshot,
                    compare_args.document_id,
                    compare_args.version_a,
                    compare_args.version_b,
                )
            return ToolOutcome(
                task.id,
                task.tool,
                task.subquestion_id,
                evidences=[evidence],
                data={"counts": diff.get("counts", {}), "operation": "compare_versions"},
            )

        if task.tool == ToolName.CALCULATE:
            calculate_args = CalculateArgs.model_validate(task.args)
            text, numeric = _calculate(calculate_args)
            calc_data: dict[str, Any] = {
                "operation": calculate_args.operation,
                "value": text,
                "numeric_value": numeric,
                "unit": calculate_args.unit,
                "inputs": calculate_args.operands,
            }
            return ToolOutcome(task.id, task.tool, task.subquestion_id, evidences=[], data=calc_data)

        if task.tool == ToolName.SEARCH_KNOWLEDGE_GRAPH:
            if not settings.graph_enabled:
                return _failure(task, ToolErrorKind.UNAVAILABLE, "Graph retrieval is disabled")
            return _failure(task, ToolErrorKind.UNAVAILABLE, "Graph adapter is not configured in this deployment")

        return _failure(task, ToolErrorKind.INVALID_INPUT, f"Unknown tool: {task.tool}")

    except PydanticValidationError as exc:
        return _failure(task, ToolErrorKind.INVALID_INPUT, f"Invalid tool arguments: {str(exc)[:200]}")
    except ToolInputError as exc:
        return _failure(task, ToolErrorKind.INVALID_INPUT, str(exc))
    except TableQueryError as exc:
        try:
            kind = ToolErrorKind(exc.kind)
        except ValueError:
            kind = ToolErrorKind.INVALID_INPUT
        message = "Requested evidence is not in the authorized scope" if kind == ToolErrorKind.FORBIDDEN else exc.message
        return _failure(task, kind, message)
    except ForbiddenError:
        return _failure(task, ToolErrorKind.FORBIDDEN, "Requested evidence is not in the authorized scope")
    except UnavailableError as exc:
        return _failure(task, ToolErrorKind.UNAVAILABLE, exc.message)
    except RagError as exc:
        return _failure(task, ToolErrorKind.UNAVAILABLE, exc.message, retryable=exc.retryable)
    except TimeoutError:
        return _failure(task, ToolErrorKind.TIMEOUT, "Tool timed out", retryable=True)
    except Exception as exc:  # noqa: BLE001 - tool errors are typed, never raw internals
        return _failure(task, ToolErrorKind.TRANSIENT, f"Tool dependency failed: {type(exc).__name__}", retryable=True)
