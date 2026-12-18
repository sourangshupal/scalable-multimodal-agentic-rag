from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

import structlog

from rag.agents.budget import RunBudget
from rag.agents.graph import build_agent_graph
from rag.agents.state import AgentContext, QueryRequestSpec
from rag.domain.models import AuthContext, Citation, Evidence, EvidenceGrade, QueryUsage, SubQuestion
from rag.observability.metrics import metrics
from rag.observability.tracing import Tracer, get_tracer
from rag.retrieval.service import RetrievalService
from rag.runtime import Runtime
from rag.storage import repositories as repo

logger = structlog.get_logger(__name__)


@dataclass
class AgentRunResult:
    run_id: UUID
    status: str
    mode: str
    selected_path: str | None
    answer: str
    citations: list[Citation] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    usage: QueryUsage = field(default_factory=QueryUsage)
    trace_id: str | None = None
    trace_summary: dict[str, Any] = field(default_factory=dict)
    evidence: list[Evidence] = field(default_factory=list)
    tool_results: list[dict[str, Any]] = field(default_factory=list)


def sanitize_trace(state: dict[str, Any]) -> dict[str, Any]:
    plan: list[SubQuestion] = state.get("plan") or []
    grades: dict[str, EvidenceGrade] = state.get("grades") or {}
    errors = state.get("errors") or []
    tool_results = state.get("tool_results") or []
    return {
        "route": state.get("route"),
        "selected_path": state.get("selected_path"),
        "plan": [{"id": sq.id, "question": sq.question, "expected_kind": sq.expected_kind} for sq in plan],
        "grades": {sid: {"status": grade.status, "evidence_count": len(grade.evidence_ids)} for sid, grade in grades.items()},
        "retrieval_rounds": int(state.get("retrieval_round") or 0),
        "tool_calls": int(state.get("tool_calls") or 0),
        "steps": int(state.get("steps") or 0),
        "tools": [tr.get("tool") for tr in tool_results],
        "errors": [{"kind": err.kind.value, "tool": err.tool.value if err.tool else None} for err in errors],
        "repair_count": int(state.get("repair_count") or 0),
        "correction_round": int(state.get("correction_round") or 0),
        "limitations": list(state.get("limitations") or []),
    }


async def run_agent_query(
    runtime: Runtime,
    auth: AuthContext,
    run_id: UUID,
    request: QueryRequestSpec,
    *,
    checkpointer: Any = None,
    tracer: Tracer | None = None,
) -> AgentRunResult:
    settings = runtime.settings
    budget = RunBudget(settings)
    retrieval = RetrievalService(runtime)
    tracer = tracer or get_tracer(settings)
    ctx = AgentContext(
        runtime=runtime,
        auth=auth,
        retrieval=retrieval,
        request=request,
        budget=budget,
        run_id=run_id,
        tracer=tracer,
    )
    graph = build_agent_graph(checkpointer)
    initial: dict[str, Any] = {"run_id": str(run_id), "question": request.question, "mode": request.mode}
    config: dict[str, Any] = {"recursion_limit": max(25, settings.max_agent_steps * 4)}
    if checkpointer is not None:
        config["configurable"] = {"thread_id": str(run_id)}
    started = time.perf_counter()
    with tracer.span("query.run", trace_id=str(run_id), attributes={"mode": request.mode}) as span_record:
        try:
            final_state: dict[str, Any] = await graph.ainvoke(initial, config=config, context=ctx)
        except Exception as exc:  # noqa: BLE001 - convert unexpected failures into the response contract
            logger.exception("agent_run_failed", run_id=str(run_id))
            final_state = {
                "status": "failed",
                "selected_path": state_path(request.mode),
                "final_answer": "The query failed during execution.",
                "citations": [],
                "limitations": [f"internal_error:{type(exc).__name__}"],
                "evidence": [],
            }
            span_record["error"] = type(exc).__name__
    latency_ms = int((time.perf_counter() - started) * 1000)
    usage = QueryUsage(
        retrieval_rounds=budget.retrieval_rounds,
        tool_calls=budget.tool_calls,
        latency_ms=latency_ms,
        input_tokens=budget.token_usage.input_tokens,
        output_tokens=budget.token_usage.output_tokens,
        estimated_cost_usd=budget.token_usage.estimated_cost_usd,
    )
    status = str(final_state.get("status") or "failed")
    evidences: list[Evidence] = list(final_state.get("evidence") or [])
    result = AgentRunResult(
        run_id=run_id,
        status=status,
        mode=request.mode,
        selected_path=final_state.get("selected_path") or state_path(request.mode),
        answer=str(final_state.get("final_answer") or ""),
        citations=list(final_state.get("citations") or []),
        limitations=list(final_state.get("limitations") or []),
        usage=usage,
        trace_id=str(run_id),
        trace_summary=sanitize_trace(final_state) if request.include_trace else {},
        evidence=evidences,
        tool_results=list(final_state.get("tool_results") or []),
    )
    with runtime.session_factory() as session:
        for evidence in evidences:
            repo.add_query_evidence(session, run_id, auth.tenant_id, evidence)
        run = repo.get_query_run(session, auth.tenant_id, run_id)
        if run is not None:
            result_payload = {
                "run_id": str(run_id),
                "status": status,
                "mode": request.mode,
                "selected_path": result.selected_path,
                "answer": result.answer,
                "citations": [c.model_dump(mode="json") for c in result.citations],
                "limitations": result.limitations,
                "usage": usage.model_dump(),
                "trace_id": result.trace_id,
            }
            if request.include_trace:
                result_payload["trace"] = result.trace_summary
            repo.complete_query_run(
                session,
                run,
                status=status,
                selected_path=result.selected_path,
                result=result_payload,
                usage=usage.model_dump(),
            )
        session.commit()
    metrics.observe("rag_query_latency_ms", float(latency_ms))
    metrics.inc("rag_queries_total", status=status)
    if status in ("failed", "insufficient_evidence"):
        metrics.inc("rag_query_non_success_total")
    return result


def state_path(mode: str) -> str:
    if mode == "baseline":
        return "baseline"
    if mode == "advanced":
        return "advanced_fast"
    return "adaptive"
