from __future__ import annotations

import asyncio
import json
import time
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy.orm import Session

from rag.agents.runner import AgentRunResult, run_agent_query
from rag.agents.state import QueryRequestSpec
from rag.api.deps import get_auth, get_runtime, get_session
from rag.api.schemas import QueryRequest, QueryResponse
from rag.domain.errors import ConflictError, NotFoundError, OverloadedError
from rag.domain.ids import sha256_text
from rag.domain.models import AuthContext, QueryUsage
from rag.security import grants
from rag.storage import repositories as repo

router = APIRouter(prefix="/queries", tags=["queries"])


def _result_payload(result: AgentRunResult, *, include_trace: bool) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "run_id": str(result.run_id),
        "status": result.status,
        "mode": result.mode,
        "selected_path": result.selected_path,
        "answer": result.answer,
        "citations": [citation.model_dump(mode="json") for citation in result.citations],
        "limitations": result.limitations,
        "usage": result.usage.model_dump(),
        "trace_id": result.trace_id,
    }
    if include_trace:
        payload["trace"] = result.trace_summary or None
    return payload


@router.post("", response_model=QueryResponse)
async def ask(
    body: QueryRequest,
    http_request: Request,
    auth: AuthContext = Depends(get_auth),
    session: Session = Depends(get_session),
    runtime=Depends(get_runtime),
) -> dict[str, Any]:
    semaphore: asyncio.Semaphore = http_request.app.state.query_semaphore
    acquired = False
    try:
        await asyncio.wait_for(semaphore.acquire(), timeout=0.05)
        acquired = True
    except TimeoutError:
        raise OverloadedError("Too many concurrent queries; retry shortly", retryable=True) from None
    try:
        run = repo.create_query_run(
            session, auth.tenant_id, auth.principal_id, body.mode, sha256_text(body.question)
        )
        session.commit()
        spec = QueryRequestSpec(
            question=body.question,
            mode=body.mode,
            document_ids=body.document_ids or None,
            date_from=body.filters.date_from,
            date_to=body.filters.date_to,
            historical_version_ids=body.version_ids if body.historical else None,
            include_trace=body.include_trace,
        )
        result = await run_agent_query(runtime, auth, run.id, spec)
        return _result_payload(result, include_trace=body.include_trace)
    finally:
        if acquired:
            semaphore.release()


def _load_own_run(session: Session, auth: AuthContext, run_id: UUID):
    run = repo.get_query_run(session, auth.tenant_id, run_id)
    if run is None or run.principal_id != auth.principal_id:
        raise NotFoundError("Query run not found")
    return run


@router.get("/{run_id}", response_model=QueryResponse)
def get_query_result(
    run_id: UUID,
    auth: AuthContext = Depends(get_auth),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    run = _load_own_run(session, auth, run_id)
    if run.result:
        payload = dict(run.result)
        if run.status != payload.get("status"):
            payload["status"] = run.status
        return payload
    return {
        "run_id": str(run.id),
        "status": run.status,
        "mode": run.mode,
        "selected_path": run.selected_path,
        "answer": "",
        "citations": [],
        "limitations": [],
        "usage": run.usage or QueryUsage().model_dump(),
        "trace_id": run.trace_id,
    }


@router.get("/{run_id}/events")
async def query_events(
    run_id: UUID,
    auth: AuthContext = Depends(get_auth),
    runtime=Depends(get_runtime),
) -> StreamingResponse:
    with runtime.session_factory() as session:
        _load_own_run(session, auth, run_id)

    async def event_stream():
        started = time.time()
        last_status = None
        while True:
            with runtime.session_factory() as session:
                run = repo.get_query_run(session, auth.tenant_id, run_id)
                if run is None or run.principal_id != auth.principal_id:
                    yield 'event: error\ndata: {"code":"NOT_FOUND"}\n\n'
                    return
                status = run.status
                result = run.result
                version_rows = repo.list_query_run_versions(session, run_id)
                version_ids = [row.version_id for row in version_rows]
                if version_ids:
                    authorized = grants.authorize_version_ids(session, auth, version_ids)
                    if len(authorized) != len(set(version_ids)):
                        yield 'event: error\ndata: {"code":"REVOKED","message":"Authorization changed; closing stream"}\n\n'
                        return
            if status != last_status:
                yield f"event: progress\ndata: {json.dumps({'run_id': str(run_id), 'status': status})}\n\n"
                last_status = status
            if status not in ("queued", "running") or result:
                yield f"event: final\ndata: {json.dumps({'run_id': str(run_id), 'status': status, 'result': result})}\n\n"
                yield "event: done\ndata: {}\n\n"
                return
            if time.time() - started > 30:
                yield 'event: timeout\ndata: {"status":"running"}\n\n'
                return
            await asyncio.sleep(0.5)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/{run_id}/cancel")
def cancel_query(
    run_id: UUID,
    auth: AuthContext = Depends(get_auth),
    session: Session = Depends(get_session),
) -> JSONResponse:
    run = _load_own_run(session, auth, run_id)
    if run.status in ("completed", "partial", "insufficient_evidence", "degraded", "failed"):
        raise ConflictError("Query run already completed", code="QUERY_ALREADY_COMPLETED")
    if run.status != "cancelled":
        run.status = "cancelled"
        run.completed_at = repo.utcnow()
        session.commit()
    return JSONResponse(status_code=202, content={"run_id": str(run.id), "status": run.status})
