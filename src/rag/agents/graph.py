from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, cast

import structlog
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime as LGRuntime

from rag.agents import planner
from rag.agents.state import AgentContext, AgentState
from rag.agents.tools import ToolOutcome, execute_tool_blocking
from rag.domain.models import (
    AnswerDraft,
    Citation,
    Claim,
    Evidence,
    EvidenceGrade,
    SubQuestion,
    TokenUsage,
    ToolError,
    ToolErrorKind,
    ToolTask,
)
from rag.security import grants
from rag.storage import repositories as repo

logger = structlog.get_logger(__name__)


@contextmanager
def _span(ctx: AgentContext, name: str, attributes: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
    tracer = getattr(ctx, "tracer", None)
    if tracer is None:
        yield {}
        return
    with tracer.span(name, trace_id=str(ctx.run_id), attributes=attributes or {}) as record:
        yield record


def _dedupe(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


async def initialize_node(state: AgentState, runtime: LGRuntime[AgentContext]) -> dict[str, Any]:
    ctx = runtime.context
    settings = ctx.runtime.settings
    with _span(ctx, "query.initialize", {"mode": ctx.request.mode}):
        question = " ".join((state.get("question") or ctx.request.question or "").split())[:2000]
        with ctx.runtime.session_factory() as session:
            snapshot = ctx.retrieval.resolve_snapshot(
                session,
                ctx.auth,
                document_ids=ctx.request.document_ids,
                historical_version_ids=ctx.request.historical_version_ids,
                date_from=ctx.request.date_from,
                date_to=ctx.request.date_to,
            )
            repo.add_query_run_versions(
                session,
                ctx.run_id,
                ctx.auth.tenant_id,
                [(ref.document_id, ref.version_id) for ref in snapshot.refs],
            )
            run = repo.get_query_run(session, ctx.auth.tenant_id, ctx.run_id)
            if run is not None:
                run.snapshot_id = snapshot.snapshot_id
            session.commit()
        ctx.snapshot = snapshot
        await ctx.budget.reserve_step()
        return {
            "run_id": str(ctx.run_id),
            "question": question,
            "snapshot_id": str(snapshot.snapshot_id),
            "mode": ctx.request.mode,
            "route": "",
            "plan": [],
            "pending_tasks": [],
            "evidence": [],
            "subquestion_evidence": {},
            "tool_results": [],
            "grades": {},
            "retrieval_round": 0,
            "max_retrieval_rounds": settings.max_retrieval_rounds,
            "steps": 1,
            "tool_calls": 0,
            "token_usage": TokenUsage(),
            "estimated_cost": 0.0,
            "attempted_signatures": [],
            "errors": [],
            "draft": None,
            "verification": None,
            "repair_count": 0,
            "status": "running",
            "final_answer": "",
            "citations": [],
            "limitations": [],
            "correction_round": 0,
        }


async def route_node(state: AgentState, runtime: LGRuntime[AgentContext]) -> dict[str, Any]:
    ctx = runtime.context
    await ctx.budget.reserve_step()
    with _span(ctx, "query.route", {"mode": state.get("mode")}):
        question = state.get("question", "")
        settings = ctx.runtime.settings
        limitations = list(state.get("limitations") or [])
        if planner.has_visual_intent(question) and not settings.visual_enabled:
            limitations = _dedupe(limitations + ["visual_retrieval_disabled_or_unavailable"])
        guard = planner.heuristic_route(question, settings)
        if guard == "unsupported":
            return {
                "route": "unsupported",
                "selected_path": "abstained_unsupported",
                "limitations": _dedupe(limitations + ["question_outside_supported_scope"]),
            }
        mode = state.get("mode") or "adaptive"
        if mode == "baseline":
            return {"route": "simple", "selected_path": "baseline", "limitations": limitations}
        if mode == "advanced":
            return {"route": "simple", "selected_path": "advanced_fast", "limitations": limitations}
        decision, usage = await planner.route_question(question, ctx)
        await ctx.budget.add_usage(usage)
        if decision == "unsupported":
            return {
                "route": "unsupported",
                "selected_path": "abstained_unsupported",
                "limitations": _dedupe(limitations + ["question_outside_supported_scope"]),
            }
        if decision == "simple":
            return {"route": "simple", "selected_path": "advanced_fast", "limitations": limitations}
        return {"route": "complex", "selected_path": "agentic", "limitations": limitations}


def _fast_retrieve(ctx: AgentContext, state: AgentState) -> tuple[list[Evidence], dict[str, Any]]:
    settings = ctx.runtime.settings
    mode = state.get("mode") or "adaptive"
    selected = state.get("selected_path")
    with ctx.runtime.session_factory() as session:
        if mode == "baseline":
            evidences = ctx.retrieval.dense_search(
                session,
                ctx.auth,
                ctx.snapshot,
                state["question"],
                limit=settings.rerank_top_k,
                document_ids=ctx.request.document_ids,
                date_from=ctx.request.date_from,
                date_to=ctx.request.date_to,
            )
            return evidences, {"mode": "baseline_dense", "candidates": len(evidences)}
        evidences, meta = ctx.retrieval.full_text_search(
            session,
            ctx.auth,
            ctx.snapshot,
            state["question"],
            limit=settings.rerank_top_k,
            document_ids=ctx.request.document_ids,
            date_from=ctx.request.date_from,
            date_to=ctx.request.date_to,
        )
        return evidences, {
            "mode": selected or "advanced",
            "candidates": meta.get("candidates"),
            "degraded_rerank": meta.get("degraded_rerank", False),
            "truncated_by_budget": meta.get("truncated_by_budget", False),
        }


async def fast_path_node(state: AgentState, runtime: LGRuntime[AgentContext]) -> dict[str, Any]:
    ctx = runtime.context
    plan = [SubQuestion(id="sq1", question=state.get("question", ""), expected_kind=None)]
    if ctx.snapshot is None or not ctx.snapshot.refs:
        return {
            "plan": plan,
            "subquestion_evidence": {"sq1": []},
            "retrieval_round": 0,
            "limitations": _dedupe(list(state.get("limitations") or []) + ["no_authorized_active_documents"]),
        }
    await ctx.budget.reserve_step()
    with _span(ctx, "query.fast_path", {"selected_path": state.get("selected_path"), "mode": state.get("mode")}):
        evidences, meta = await asyncio.to_thread(_fast_retrieve, ctx, state)
    await ctx.budget.reserve_retrieval_round()
    limitations = list(state.get("limitations") or [])
    if meta.get("degraded_rerank"):
        limitations.append("reranker_unavailable_fallback_to_fused_ranking")
    if meta.get("truncated_by_budget"):
        limitations.append("context_truncated_by_token_budget")
    return {
        "plan": plan,
        "evidence": evidences,
        "subquestion_evidence": {"sq1": [str(e.evidence_id) for e in evidences]},
        "tool_results": [
            {
                "task_id": "fast_path",
                "tool": state.get("selected_path") or "advanced_fast",
                "subquestion_id": "sq1",
                "data": {"meta": meta},
            }
        ],
        "results_meta": meta,
        "limitations": _dedupe(limitations),
        "retrieval_round": 1,
        "steps": int(state.get("steps") or 0) + 1,
    }


async def plan_node(state: AgentState, runtime: LGRuntime[AgentContext]) -> dict[str, Any]:
    ctx = runtime.context
    await ctx.budget.reserve_step()
    with _span(ctx, "query.plan", {}):
        plan, usage = await planner.plan_question(state.get("question", ""), ctx)
        await ctx.budget.add_usage(usage)
        tasks = planner.tasks_for_plan(plan, state.get("question", ""), ctx.runtime.settings)
        attempted = list(state.get("attempted_signatures") or [])
        for task in tasks:
            signature = planner.canonical_task_signature(task)
            if signature not in attempted:
                attempted.append(signature)
        return {
            "plan": plan,
            "pending_tasks": tasks,
            "attempted_signatures": attempted,
            "steps": int(state.get("steps") or 0) + 1,
            "token_usage": ctx.budget.token_usage,
        }


async def dispatch_node(state: AgentState, runtime: LGRuntime[AgentContext]) -> dict[str, Any]:
    ctx = runtime.context
    settings = ctx.runtime.settings
    budget = ctx.budget
    await budget.reserve_step()
    tasks: list[ToolTask] = list(state.get("pending_tasks") or [])
    if not tasks:
        return {"pending_tasks": [], "steps": int(state.get("steps") or 0) + 1}
    if not await budget.reserve_retrieval_round():
        return {
            "pending_tasks": [],
            "limitations": _dedupe(list(state.get("limitations") or []) + ["retrieval_budget_exhausted"]),
            "steps": int(state.get("steps") or 0) + 1,
        }
    semaphore = asyncio.Semaphore(settings.max_concurrent_tools)

    async def run_one(task: ToolTask) -> ToolOutcome:
        if budget.expired():
            return ToolOutcome(
                task_id=task.id,
                tool=task.tool,
                subquestion_id=task.subquestion_id,
                error=ToolError(
                    kind=ToolErrorKind.TIMEOUT, message="Query deadline exceeded", tool=task.tool, task_id=task.id
                ),
            )
        if not await budget.reserve_tool_call():
            return ToolOutcome(
                task_id=task.id,
                tool=task.tool,
                subquestion_id=task.subquestion_id,
                error=ToolError(
                    kind=ToolErrorKind.UNAVAILABLE,
                    message="Tool call budget exhausted",
                    tool=task.tool,
                    task_id=task.id,
                ),
            )
        async with semaphore:
            remaining = max(1.0, min(25.0, budget.remaining_seconds()))
            try:
                return await asyncio.wait_for(asyncio.to_thread(execute_tool_blocking, ctx, task), timeout=remaining)
            except TimeoutError:
                return ToolOutcome(
                    task_id=task.id,
                    tool=task.tool,
                    subquestion_id=task.subquestion_id,
                    error=ToolError(
                        kind=ToolErrorKind.TIMEOUT, message="Tool timeout", tool=task.tool, task_id=task.id, retryable=True
                    ),
                )
            except Exception as exc:  # noqa: BLE001
                return ToolOutcome(
                    task_id=task.id,
                    tool=task.tool,
                    subquestion_id=task.subquestion_id,
                    error=ToolError(
                        kind=ToolErrorKind.TRANSIENT,
                        message=f"Tool execution failed: {type(exc).__name__}",
                        tool=task.tool,
                        task_id=task.id,
                        retryable=True,
                    ),
                )

    with _span(ctx, "query.dispatch", {"tasks": [t.tool.value for t in tasks], "round": budget.retrieval_rounds}):
        outcomes = await asyncio.gather(*(run_one(task) for task in tasks))

    evidences: list[Evidence] = []
    subquestion_evidence = {key: list(value) for key, value in (state.get("subquestion_evidence") or {}).items()}
    errors: list[ToolError] = []
    tool_results: list[dict[str, Any]] = list(state.get("tool_results") or [])
    for outcome in outcomes:
        if outcome.error is not None:
            errors.append(outcome.error)
        if outcome.evidences:
            evidences.extend(outcome.evidences)
            bucket = subquestion_evidence.setdefault(outcome.subquestion_id, [])
            for evidence in outcome.evidences:
                key = str(evidence.evidence_id)
                if key not in bucket:
                    bucket.append(key)
        tool_results.append(
            {
                "task_id": outcome.task_id,
                "tool": outcome.tool.value,
                "subquestion_id": outcome.subquestion_id,
                "data": outcome.data,
                "evidence_ids": [str(e.evidence_id) for e in outcome.evidences],
                "error": outcome.error.model_dump(mode="json") if outcome.error else None,
            }
        )
    return {
        "evidence": evidences,
        "subquestion_evidence": subquestion_evidence,
        "errors": errors,
        "tool_results": tool_results,
        "pending_tasks": [],
        "retrieval_round": budget.retrieval_rounds,
        "tool_calls": budget.tool_calls,
        "steps": int(state.get("steps") or 0) + 1,
    }


async def merge_node(state: AgentState, runtime: LGRuntime[AgentContext]) -> dict[str, Any]:
    ctx = runtime.context
    with _span(ctx, "query.merge", {"evidence": len(state.get("evidence") or [])}):
        return {"steps": int(state.get("steps") or 0) + 1}


async def grade_node(state: AgentState, runtime: LGRuntime[AgentContext]) -> dict[str, Any]:
    ctx = runtime.context
    await ctx.budget.reserve_step()
    plan: list[SubQuestion] = list(state.get("plan") or [])
    by_id = {str(e.evidence_id): e for e in (state.get("evidence") or [])}
    subq_map = state.get("subquestion_evidence") or {}
    grades: dict[str, EvidenceGrade] = {}
    with _span(ctx, "query.grade", {"subquestions": len(plan)}):
        for subq in plan:
            ids = subq_map.get(subq.id, [])
            evidences = [by_id[eid] for eid in ids if eid in by_id]
            grade, usage = await planner.grade_subquestion(subq, evidences, ctx)
            await ctx.budget.add_usage(usage)
            grades[subq.id] = grade
    return {
        "grades": grades,
        "steps": int(state.get("steps") or 0) + 1,
        "token_usage": ctx.budget.token_usage,
    }


def after_route(state: AgentState) -> str:
    route = state.get("route") or "unsupported"
    if route == "simple":
        return "simple"
    if route == "complex":
        return "complex"
    return "unsupported"


def after_grade(state: AgentState) -> str:
    plan = state.get("plan") or []
    grades = state.get("grades") or {}
    if not plan:
        return "abstain"
    all_supported = all(
        (grades.get(sq.id) is not None and grades[sq.id].status == "supported") for sq in plan
    )
    if all_supported:
        if (
            state.get("route") == "complex"
            and planner.needs_structured_computation(cast(dict[str, Any], state))
            and int(state.get("retrieval_round") or 0) < int(state.get("max_retrieval_rounds") or 3)
        ):
            return "correct"
        return "synthesize"
    if (
        state.get("route") == "complex"
        and int(state.get("retrieval_round") or 0) < int(state.get("max_retrieval_rounds") or 3)
    ):
        return "correct"
    return "abstain"


async def correct_node(state: AgentState, runtime: LGRuntime[AgentContext]) -> dict[str, Any]:
    ctx = runtime.context
    await ctx.budget.reserve_step()
    plan: list[SubQuestion] = list(state.get("plan") or [])
    grades: dict[str, EvidenceGrade] = state.get("grades") or {}
    settings = ctx.runtime.settings
    attempted = set(state.get("attempted_signatures") or [])
    new_tasks: list[ToolTask] = []
    with _span(ctx, "query.correct", {"round": int(state.get("correction_round") or 0) + 1}):
        need_calc = planner.needs_structured_computation(cast(dict[str, Any], state))
        for subq in plan:
            grade = grades.get(subq.id)
            supported = grade is not None and grade.status == "supported"
            if supported and not need_calc:
                continue
            missing_fact = (grade.missing_fact if grade else None) or subq.question
            task = planner.numeric_table_task(ctx, cast(dict[str, Any], state), subq, attempted) if need_calc else None
            if task is None and not supported:
                task = planner.corrective_task(subq, missing_fact, state.get("question", ""), attempted, settings)
            if task is not None:
                attempted.add(planner.canonical_task_signature(task))
                new_tasks.append(task)
    return {
        "pending_tasks": new_tasks,
        "attempted_signatures": list(attempted),
        "correction_round": int(state.get("correction_round") or 0) + 1,
        "steps": int(state.get("steps") or 0) + 1,
    }


def after_correct(state: AgentState) -> str:
    if state.get("pending_tasks"):
        return "dispatch"
    plan = state.get("plan") or []
    grades = state.get("grades") or {}
    if plan and all(grades.get(sq.id) is not None and grades[sq.id].status == "supported" for sq in plan):
        return "synthesize"
    return "abstain"


async def synthesize_node(state: AgentState, runtime: LGRuntime[AgentContext]) -> dict[str, Any]:
    ctx = runtime.context
    await ctx.budget.reserve_step()
    with _span(ctx, "query.synthesize", {"evidence": len(state.get("evidence") or [])}):
        draft, usage, limitations, _method = await planner.synthesize_draft(ctx, cast(dict[str, Any], state))
        await ctx.budget.add_usage(usage)
    return {
        "draft": draft,
        "limitations": _dedupe(list(limitations)),
        "steps": int(state.get("steps") or 0) + 1,
        "token_usage": ctx.budget.token_usage,
    }


async def verify_node(state: AgentState, runtime: LGRuntime[AgentContext]) -> dict[str, Any]:
    ctx = runtime.context
    await ctx.budget.reserve_step()
    draft = state.get("draft")
    if draft is None:
        return {"verification": None, "steps": int(state.get("steps") or 0) + 1}
    with _span(ctx, "query.verify", {"claims": len(draft.claims)}):
        result, usage = await planner.verify_claims(
            ctx, draft, list(state.get("evidence") or []), list(state.get("tool_results") or [])
        )
        await ctx.budget.add_usage(usage)
    return {
        "verification": result,
        "steps": int(state.get("steps") or 0) + 1,
        "token_usage": ctx.budget.token_usage,
    }


def after_verify(state: AgentState) -> str:
    verification = state.get("verification")
    if verification is None or not verification.claims:
        return "abstain"
    supported = [c for c in verification.claims if c.status == "supported"]
    not_supported = [c for c in verification.claims if c.status != "supported"]
    if supported and not not_supported:
        return "finalize"
    if not_supported and int(state.get("repair_count") or 0) == 0:
        return "repair"
    if supported:
        return "finalize"
    return "abstain"


async def repair_node(state: AgentState, runtime: LGRuntime[AgentContext]) -> dict[str, Any]:
    ctx = runtime.context
    await ctx.budget.reserve_step()
    verification = state.get("verification")
    supported = [claim for claim in (verification.claims if verification else []) if claim.status == "supported"]
    new_draft = AnswerDraft(claims=[Claim(text=c.text, evidence_ids=list(c.evidence_ids)) for c in supported])
    return {
        "draft": new_draft,
        "repair_count": int(state.get("repair_count") or 0) + 1,
        "steps": int(state.get("steps") or 0) + 1,
    }


async def abstain_node(state: AgentState, runtime: LGRuntime[AgentContext]) -> dict[str, Any]:
    ctx = runtime.context
    limitations = list(state.get("limitations") or [])
    if state.get("route") == "unsupported" or state.get("selected_path") == "abstained_unsupported":
        answer = "I cannot answer this question: it is outside the supported knowledge-base query scope."
        limitations.append("question_outside_supported_scope")
    else:
        if ctx.snapshot is not None and not ctx.snapshot.refs:
            limitations.append("no_authorized_active_documents")
        if ctx.budget.expired():
            limitations.append("deadline_exceeded")
        for error in state.get("errors") or []:
            if error.kind == ToolErrorKind.UNAVAILABLE:
                limitations.append(f"dependency_unavailable:{error.tool.value if error.tool else 'tool'}")
            elif error.kind == ToolErrorKind.TIMEOUT:
                limitations.append("tool_timeout")
        answer = "I could not find sufficient evidence in the authorized documents to answer this question."
    return {
        "status": "insufficient_evidence",
        "final_answer": answer,
        "citations": [],
        "limitations": _dedupe(limitations),
        "steps": int(state.get("steps") or 0) + 1,
        "token_usage": ctx.budget.token_usage,
    }


async def finalize_node(state: AgentState, runtime: LGRuntime[AgentContext]) -> dict[str, Any]:
    ctx = runtime.context
    await ctx.budget.reserve_step()
    with _span(ctx, "query.finalize", {}):
        verification = state.get("verification")
        limitations = _dedupe(list(state.get("limitations") or []))
        verification_claims = verification.claims if verification else []
        supported = [claim for claim in verification_claims if claim.status == "supported"]
        evidence_by_id = {str(e.evidence_id): e for e in (state.get("evidence") or [])}
        snapshot_ids = set(ctx.snapshot.version_ids) if ctx.snapshot is not None else set()
        with ctx.runtime.session_factory() as session:
            authorized = grants.authorize_version_ids(session, ctx.auth, {e.version_id for e in evidence_by_id.values()})
        citations: list[Citation] = []
        label_map: dict[str, str] = {}
        rendered_claims: list[tuple[str, list[str]]] = []
        for claim in supported:
            cited: list[Evidence] = []
            missing = False
            for evidence_id in claim.evidence_ids:
                evidence = evidence_by_id.get(str(evidence_id))
                if evidence is None or evidence.version_id not in authorized or (
                    snapshot_ids and evidence.version_id not in snapshot_ids
                ):
                    missing = True
                    break
                cited.append(evidence)
            if missing or not cited:
                continue
            labels: list[str] = []
            for evidence in cited:
                key = str(evidence.evidence_id)
                if key not in label_map:
                    label = f"E{len(label_map) + 1}"
                    label_map[key] = label
                    ref = ctx.snapshot.by_version.get(evidence.version_id) if ctx.snapshot else None
                    citations.append(
                        Citation(
                            label=label,
                            evidence_id=evidence.evidence_id,
                            document_title=ref.document_title if ref else evidence.title,
                            version_id=evidence.version_id,
                            page_numbers=list(evidence.page_numbers),
                            kind=evidence.kind,
                        )
                    )
                labels.append(label_map[key])
            rendered_claims.append((claim.text, labels))
        if not rendered_claims:
            return {
                "status": "insufficient_evidence",
                "final_answer": "I could not find sufficient evidence in the authorized documents to answer this question.",
                "citations": [],
                "limitations": _dedupe(limitations + ["evidence_no_longer_authorized_or_supported"]),
                "steps": int(state.get("steps") or 0) + 1,
            }
        if any(claim.status != "supported" for claim in verification_claims):
            limitations.append("some_claims_removed_by_verification")
        status = "completed" if not limitations else "partial"
        if ctx.budget.expired():
            limitations.append("deadline_exceeded")
            status = "degraded"
        answer = " ".join(f"{text} " + "".join(f"[{label}]" for label in labels) for text, labels in rendered_claims)
        return {
            "status": status,
            "final_answer": answer,
            "citations": citations,
            "limitations": _dedupe(limitations),
            "steps": int(state.get("steps") or 0) + 1,
        }


def build_agent_graph(checkpointer: Any = None):
    graph = StateGraph(AgentState, context_schema=AgentContext)
    graph.add_node("initialize", initialize_node)
    graph.add_node("route", route_node)
    graph.add_node("fast_path", fast_path_node)
    graph.add_node("plan", plan_node)
    graph.add_node("dispatch", dispatch_node)
    graph.add_node("merge", merge_node)
    graph.add_node("grade", grade_node)
    graph.add_node("correct", correct_node)
    graph.add_node("synthesize", synthesize_node)
    graph.add_node("verify", verify_node)
    graph.add_node("repair", repair_node)
    graph.add_node("abstain", abstain_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "initialize")
    graph.add_edge("initialize", "route")
    graph.add_conditional_edges(
        "route",
        after_route,
        {"simple": "fast_path", "complex": "plan", "unsupported": "abstain"},
    )
    graph.add_edge("fast_path", "grade")
    graph.add_edge("plan", "dispatch")
    graph.add_edge("dispatch", "merge")
    graph.add_edge("merge", "grade")
    graph.add_conditional_edges(
        "grade",
        after_grade,
        {"synthesize": "synthesize", "correct": "correct", "abstain": "abstain"},
    )
    graph.add_conditional_edges(
        "correct",
        after_correct,
        {"dispatch": "dispatch", "abstain": "abstain", "synthesize": "synthesize"},
    )
    graph.add_edge("synthesize", "verify")
    graph.add_conditional_edges(
        "verify",
        after_verify,
        {"repair": "repair", "finalize": "finalize", "abstain": "abstain"},
    )
    graph.add_edge("repair", "verify")
    graph.add_edge("abstain", END)
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)
