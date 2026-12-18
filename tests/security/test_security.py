from __future__ import annotations

from uuid import UUID, uuid4

import pytest

from rag.agents.budget import RunBudget
from rag.agents.state import AgentContext, QueryRequestSpec
from rag.agents.tools import execute_tool_blocking
from rag.domain.models import ToolErrorKind, ToolName, ToolTask
from rag.retrieval.service import RetrievalService
from tests.helpers import TestEnv, upload_and_ingest

pytestmark = [pytest.mark.security, pytest.mark.integration]


def _ctx(env: TestEnv, token: str | None = None, question: str = "test"):
    with env.runtime.session_factory() as session:
        from rag.security.auth import resolve_auth

        auth = resolve_auth(token or env.token_a, env.settings, session)
        retrieval = RetrievalService(env.runtime)
        snapshot = retrieval.resolve_snapshot(session, auth)
    return AgentContext(
        runtime=env.runtime,
        auth=auth,
        retrieval=retrieval,
        request=QueryRequestSpec(question=question),
        budget=RunBudget(env.settings),
        run_id=uuid4(),
        snapshot=snapshot,
    )


def test_forged_tool_arguments_and_tool_allowlist(make_env):
    env = make_env()
    upload_and_ingest(env, fixture_name="policy_v1")
    ctx = _ctx(env, question="What is the notice period?")
    forged = ToolTask(
        id="t1",
        tool=ToolName.SEARCH_DOCUMENTS,
        args={
            "query": "notice period",
            "mode": "hybrid",
            "tenant_id": str(env.tenant_b),
            "version_ids": [str(uuid4())],
            "filter": {"tenant_id": str(env.tenant_b)},
        },
        subquestion_id="sq1",
    )
    outcome = execute_tool_blocking(ctx, forged)
    assert outcome.error is None and outcome.evidences
    assert all(e.tenant_id == env.tenant_a for e in outcome.evidences)
    assert all(e.version_id in ctx.snapshot.version_ids for e in outcome.evidences)

    graph_task = ToolTask(id="t2", tool=ToolName.SEARCH_KNOWLEDGE_GRAPH, args={"entity": "x"}, subquestion_id="sq1")
    graph_outcome = execute_tool_blocking(ctx, graph_task)
    assert graph_outcome.error is not None and graph_outcome.error.kind == ToolErrorKind.UNAVAILABLE
    assert "disabled" in graph_outcome.error.message.lower()

    bad_calc = ToolTask(
        id="t3",
        tool=ToolName.CALCULATE,
        args={"operation": "add", "operands": ["__import__('os').system('id')", "1"]},
        subquestion_id="sq1",
    )
    calc_outcome = execute_tool_blocking(ctx, bad_calc)
    assert calc_outcome.error is not None and calc_outcome.error.kind == ToolErrorKind.INVALID_INPUT
    assert calc_outcome.evidences == []

    valid_calc = ToolTask(id="t4", tool=ToolName.CALCULATE, args={"operation": "multiply", "operands": ["12.5", "2"], "unit": "million"}, subquestion_id="sq1")
    calc_ok = execute_tool_blocking(ctx, valid_calc)
    assert calc_ok.error is None and calc_ok.data["value"] == "25 million"

    other_tenant_ref = ToolTask(
        id="t5",
        tool=ToolName.QUERY_STRUCTURED_DATA,
        args={"table_ref": f"tenants/{env.tenant_b}/parse/x/tables/y.json", "operation": "extract"},
        subquestion_id="sq1",
    )
    ref_outcome = execute_tool_blocking(ctx, other_tenant_ref)
    assert ref_outcome.error is not None and ref_outcome.error.kind == ToolErrorKind.FORBIDDEN
    assert "not in the authorized scope" in ref_outcome.error.message

    visual_task = ToolTask(id="t6", tool=ToolName.SEARCH_VISUAL_CONTENT, args={"query": "chart"}, subquestion_id="sq1")
    visual_outcome = execute_tool_blocking(ctx, visual_task)
    assert visual_outcome.error is not None and visual_outcome.error.kind == ToolErrorKind.UNAVAILABLE

    invalid_args = ToolTask(id="t7", tool=ToolName.SEARCH_DOCUMENTS, args={"query": "", "limit": 9999}, subquestion_id="sq1")
    invalid_outcome = execute_tool_blocking(ctx, invalid_args)
    assert invalid_outcome.error is not None and invalid_outcome.error.kind == ToolErrorKind.INVALID_INPUT


def test_no_secrets_or_internal_errors_in_api_responses(make_env):
    from fastapi.testclient import TestClient

    from rag.api.app import create_app

    env = make_env()
    app = create_app(env.settings, env.runtime)
    headers = {"Authorization": f"Bearer {env.token_a}"}
    with TestClient(app) as client:
        bodies = [
            client.get("/api/v1/documents").text,
            client.get("/api/v1/capabilities", headers=headers).text,
            client.get("/api/v1/metrics", headers=headers).text,
            client.post("/api/v1/queries", headers=headers, json={"question": ""}).text,
            client.post("/api/v1/documents", headers=headers, files={"file": ("x.exe", b"MZ", "application/octet-stream")}, data={"title": "x"}).text,
        ]
        joined = "\n".join(bodies)
        for secret in (env.settings.minio_secret_key, env.settings.demo_token, "Traceback (most recent call last)"):
            assert secret not in joined
        # error envelope structure everywhere
        err = client.post("/api/v1/queries", headers=headers, json={"question": ""}).json()
        assert set(err["error"]) == {"code", "message", "request_id", "retryable"}
        assert err["error"]["request_id"]


def test_tenant_b_duplicate_lookup_has_no_cross_tenant_side_channel(make_env):
    env = make_env()
    upload_and_ingest(env, fixture_name="policy_v1")
    upload_and_ingest(env, fixture_name="policy_v2")
    b = upload_and_ingest(env, fixture_name="policy_v2", token=env.token_b)
    with env.runtime.session_factory() as session:
        from rag.ingestion import service as ingestion_service

        auth_b = env.auth(env.token_b)
        candidates = ingestion_service.list_duplicate_candidates(
            session, auth_b, UUID(b.body["document_id"]), UUID(b.body["version_id"])
        )
        tenants = set()
        for cand in candidates:
            version_row = session.get(__import__("rag.storage.tables", fromlist=["DocumentVersion"]).DocumentVersion, UUID(cand["candidate_version_id"]))
            tenants.add(version_row.tenant_id)
        assert tenants <= {env.tenant_b}
        auth_a = env.auth(env.token_a)
        from rag.domain.errors import NotFoundError

        with pytest.raises(NotFoundError):
            ingestion_service.list_duplicate_candidates(
                session, auth_a, UUID(b.body["document_id"]), UUID(b.body["version_id"])
            )
