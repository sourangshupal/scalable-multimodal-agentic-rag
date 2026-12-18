from __future__ import annotations

import asyncio
from uuid import UUID

import pytest
from sqlalchemy import select, update

from rag.agents.runner import run_agent_query
from rag.agents.state import QueryRequestSpec
from rag.domain.errors import ConflictError, PermanentIngestionError, TransientIngestionError
from rag.domain.models import VersionStatus
from rag.ingestion import indexer, lifecycle
from rag.ingestion import service as ingestion_service
from rag.ingestion.docling_pipeline import parse_document as real_parse_document
from rag.retrieval.service import RetrievalService
from rag.retrieval.table import TableQueryError
from rag.security import grants
from rag.storage import repositories as repo
from rag.storage.qdrant_store import tenant_version_filter
from rag.storage.tables import IngestionJob, Outbox
from tests.helpers import TestEnv, upload_and_ingest

pytestmark = pytest.mark.integration


def _chunks_for_version(env: TestEnv, tenant_id: UUID, version_id: UUID):
    with env.runtime.session_factory() as session:
        return repo.get_version_chunks(session, tenant_id, version_id)


def _count_points(env: TestEnv, version_id: UUID, tenant_id: UUID, collection: str | None = None) -> int:
    flt = tenant_version_filter(tenant_id, [version_id])
    return env.runtime.qdrant.count(collection or env.settings.text_collection, flt)


def _run_query(env: TestEnv, question: str, *, mode: str = "adaptive", token: str | None = None, historical: list[UUID] | None = None):
    async def _go():
        with env.runtime.session_factory() as session:
            auth = env.auth(token) if False else None
        # create run with a fresh session
        from rag.security.auth import resolve_auth

        with env.runtime.session_factory() as session:
            auth = resolve_auth(token or env.token_a, env.settings, session)
            run = repo.create_query_run(session, auth.tenant_id, auth.principal_id, mode, "hash")
            session.commit()
            run_id = run.id
        return await run_agent_query(
            env.runtime,
            auth,
            run_id,
            QueryRequestSpec(question=question, mode=mode, historical_version_ids=historical, include_trace=True),
        )

    return asyncio.run(_go())


def test_upload_exact_reuse_versions_diff_and_historical_queries(make_env):
    env = make_env()
    first = upload_and_ingest(env, fixture_name="policy_v1", idempotency_key="k-first")
    assert first.outcome == "activated"
    body = first.body
    doc_id, v1_id, _job1 = UUID(body["document_id"]), UUID(body["version_id"]), UUID(body["job_id"])
    with env.runtime.session_factory() as session:
        assert repo.get_version(session, env.tenant_a, v1_id).version_no == 1
        chunks_v1 = repo.get_version_chunks(session, env.tenant_a, v1_id)
        point_ids_v1 = sorted(c.point_id for c in chunks_v1)
        points_count_v1 = env.runtime.qdrant.count(env.settings.text_collection, tenant_version_filter(env.tenant_a, [v1_id]))

    # A02: identical source + bytes + fingerprints -> exact reuse with zero new entities
    again = upload_and_ingest(env, fixture_name="policy_v1")
    assert again.admission.status_code == 200
    assert again.body["exact_reuse"] is True
    assert again.body["version_id"] == body["version_id"]
    assert again.body["job_id"] == body["job_id"]
    # replaying the same idempotency key returns the stored original response
    replay = upload_and_ingest(env, fixture_name="policy_v1", idempotency_key="k-first")
    assert replay.admission.body == body
    with env.runtime.session_factory() as session:
        versions = repo.list_versions(session, env.tenant_a, doc_id)
        jobs = repo.list_jobs_for_document(session, env.tenant_a, doc_id)
        assert len(versions) == 1 and len(jobs) == 1
        assert sorted(c.point_id for c in repo.get_version_chunks(session, env.tenant_a, v1_id)) == point_ids_v1
    assert env.runtime.qdrant.count(env.settings.text_collection, tenant_version_filter(env.tenant_a, [v1_id])) == points_count_v1

    # A30: same idempotency key with different bytes -> conflict
    with pytest.raises(ConflictError):
        upload_and_ingest(env, fixture_name="policy_v2", idempotency_key="k-first", process=False)

    # A05/A06/A07: revised policy creates version 2; changed chunk only recomputed
    v2 = upload_and_ingest(env, fixture_name="policy_v2")
    assert v2.outcome == "activated"
    v2_id = UUID(v2.body["version_id"])
    with env.runtime.session_factory() as session:
        doc = repo.get_document(session, env.tenant_a, doc_id)
        old = repo.get_version(session, env.tenant_a, v1_id)
        new = repo.get_version(session, env.tenant_a, v2_id)
        assert new.version_no == 2 and old.status == VersionStatus.SUPERSEDED.value
        assert new.status == VersionStatus.READY.value
        assert doc.active_version_id == v2_id
        job = repo.get_job(session, env.tenant_a, UUID(v2.body["job_id"]))
        diff = job.metrics["diff"]
        assert diff["added"] == 1 and diff["removed"] == 1 and diff["unchanged"] == 4
        assert diff["embedding_inputs_reused"] == 4
        assert diff["embedding_inputs_recomputed"] == 1
        assert job.metrics["embeddings"]["dense_reused"] == 4
        assert job.metrics["embeddings"]["dense_generated"] == 1
        assert job.metrics["dedup"]["candidates"] >= 1

    # version diff endpoint service
    with env.runtime.session_factory() as session:
        auth = env.auth()
        diff = ingestion_service.version_diff(session, auth, doc_id, v2_id, v1_id)
        assert diff["counts"]["added"] == 1 and diff["counts"]["removed"] == 1
        assert diff["counts"]["unchanged"] == 4 and diff["counts"]["reused_embedding_inputs"] == 4

    # A15: default query sees new version; historical query sees retained old version
    active_answer = _run_query(env, "What is the notice period in the synthetic policy?")
    assert active_answer.status == "completed"
    assert "45" in active_answer.answer
    assert all(c.version_id == v2_id for c in active_answer.citations)
    historical = _run_query(env, "What was the notice period in version 1 of the synthetic policy?", historical=[v1_id])
    assert historical.status == "completed"
    assert "30" in historical.answer
    assert all(c.version_id == v1_id for c in historical.citations)
    # A38: no stale answer cache across version change
    assert "45" in active_answer.answer and "30" not in active_answer.answer

    # duplicate candidates visible to owner include the predecessor version
    with env.runtime.session_factory() as session:
        cands = ingestion_service.list_duplicate_candidates(session, env.auth(), doc_id, v2_id)
        assert any(c["candidate_version_id"] == str(v1_id) for c in cands)


def test_same_bytes_new_source_and_cross_tenant_isolation(make_env):
    env = make_env()
    t1 = upload_and_ingest(env, fixture_name="policy_v1", source_key="source-one")
    assert t1.outcome == "activated"
    t2 = upload_and_ingest(env, fixture_name="policy_v1", source_key="source-two")
    assert t2.outcome == "activated"
    v1a, v1b = UUID(t1.body["version_id"]), UUID(t2.body["version_id"])
    doc_a, doc_b = UUID(t1.body["document_id"]), UUID(t2.body["document_id"])
    assert doc_a != doc_b and v1a != v1b
    with env.runtime.session_factory() as session:
        chunks_a = repo.get_version_chunks(session, env.tenant_a, v1a)
        chunks_b = repo.get_version_chunks(session, env.tenant_a, v1b)
        assert set(c.point_id for c in chunks_a).isdisjoint(c.point_id for c in chunks_b)
        assert len(chunks_a) == len(chunks_b) == 5
        job_b = repo.get_job(session, env.tenant_a, UUID(t2.body["job_id"]))
        assert job_b.metrics["parse_cache_hit"] is True
        assert job_b.metrics["embeddings"]["dense_generated"] == 0
        assert job_b.metrics["embeddings"]["dense_reused"] == 5
        blobs = session.scalars(select(repo.Blob).where(repo.Blob.tenant_id == env.tenant_a)).all()
        assert len(blobs) == 1
        # A04: same bytes for tenant B -> separate scoped artifacts and vectors, no dedup side channel
        b = upload_and_ingest(env, fixture_name="policy_v1", token=env.token_b)
        assert b.outcome == "activated"
        vb = UUID(b.body["version_id"])
        doc_b2 = UUID(b.body["document_id"])
        job_b2 = repo.get_job(session, env.tenant_b, UUID(b.body["job_id"]))
        assert job_b2.metrics["parse_cache_hit"] is False
        assert job_b2.metrics["embeddings"]["dense_reused"] == 0
        chunk_b = repo.get_version_chunks(session, env.tenant_b, vb)[0]
        assert chunk_b.artifact_key is None or chunk_b.artifact_key.startswith(f"tenants/{env.tenant_b}/")
        blob_b = repo.get_blob(session, env.tenant_b, repo.get_version(session, env.tenant_b, vb).blob_id)
        assert blob_b.object_key.startswith(f"tenants/{env.tenant_b}/")
        auth_a, auth_b = env.auth(env.token_a), env.auth(env.token_b)
        assert set(grants.authorized_document_ids(session, auth_b)) == {doc_b2}
        assert doc_a not in grants.authorized_document_ids(session, auth_b)
        assert doc_b2 not in grants.authorized_document_ids(session, auth_a)
        assert grants.authorize_document(session, auth_b, doc_a) is None
        assert grants.authorize_version_ids(session, auth_b, [v1a]) == set()
        # duplicate candidates never expose another tenant's versions
        cands_b = ingestion_service.list_duplicate_candidates(session, auth_b, doc_b2, vb)
        assert all(c["candidate_document_id"] != str(doc_a) for c in cands_b)


def test_concurrent_versions_latest_desired_wins_and_fencing(make_env):
    env = make_env()
    base = upload_and_ingest(env, fixture_name="policy_v1")
    assert base.outcome == "activated"
    doc_id = UUID(base.body["document_id"])

    older = upload_and_ingest(env, fixture_name="policy_v2", source_key="synthetic-policy", process=False)
    newer = upload_and_ingest(env, fixture_name="financials", source_key="synthetic-policy", process=False)
    assert older.admission.status_code == 202 and newer.admission.status_code == 202
    v_old, v_new = UUID(older.body["version_id"]), UUID(newer.body["version_id"])
    with env.runtime.session_factory() as session:
        v_old_row = repo.get_version(session, env.tenant_a, v_old)
        v_new_row = repo.get_version(session, env.tenant_a, v_new)
        assert {v_old_row.version_no, v_new_row.version_no} == {2, 3}
        assert repo.get_document(session, env.tenant_a, doc_id).desired_version_id == v_new

    # earlier completed revision cannot roll back a later desired pointer
    outcome_old = indexer.run_ingestion_job(UUID(older.body["job_id"]), env.runtime)
    assert outcome_old == "not_desired"
    with env.runtime.session_factory() as session:
        assert repo.get_version(session, env.tenant_a, v_old).status == VersionStatus.SUPERSEDED.value
        assert repo.get_document(session, env.tenant_a, doc_id).active_version_id == UUID(base.body["version_id"])
    outcome_new = indexer.run_ingestion_job(UUID(newer.body["job_id"]), env.runtime)
    assert outcome_new == "activated"
    with env.runtime.session_factory() as session:
        assert repo.get_document(session, env.tenant_a, doc_id).active_version_id == v_new
    # duplicate delivery is idempotent
    assert indexer.run_ingestion_job(UUID(newer.body["job_id"]), env.runtime) == "skipped"

    # stale fence cannot activate (A13)
    pending = upload_and_ingest(env, fixture_name="table_units", source_key="synthetic-policy", process=False)
    job_id = UUID(pending.body["job_id"])
    with env.runtime.session_factory() as session:
        claimed = repo.claim_job(session, job_id, "worker-old", 60)
        assert claimed is not None and claimed.fencing_token == 1
        session.execute(update(IngestionJob).where(IngestionJob.id == job_id).values(lease_expires_at=repo.utcnow() - __import__("datetime").timedelta(seconds=5)))
        session.commit()
        claimed2 = repo.claim_job(session, job_id, "worker-new", 60)
        assert claimed2 is not None and claimed2.fencing_token == 2
        old_outcome = lifecycle.complete_activation(
            session,
            env.tenant_a,
            doc_id,
            UUID(pending.body["version_id"]),
            job_id,
            "worker-old",
            1,
            manifest_key="x",
            expected_text_points=0,
            expected_visual_points=0,
            visual_status="disabled",
        )
        assert old_outcome == "fence_lost"
        # newer worker can still complete cleanly
        session.execute(update(IngestionJob).where(IngestionJob.id == job_id).values(state="QUEUED", lease_owner=None, lease_expires_at=None))
        session.commit()
    assert indexer.run_ingestion_job(job_id, env.runtime) == "activated"


def test_parse_failure_retry_and_crash_before_activation(make_env, monkeypatch):
    env = make_env()
    good = upload_and_ingest(env, fixture_name="policy_v1", source_key="stable-policy")
    assert good.outcome == "activated"
    good_version = UUID(good.body["version_id"])

    # permanent parse failure: old active version is retained, no staged evidence becomes active
    def failing_parse(*args, **kwargs):
        raise PermanentIngestionError("simulated parser failure", code="PARSE_FAILED")

    monkeypatch.setattr(indexer, "parse_document", failing_parse)
    bad = upload_and_ingest(env, fixture_name="policy_v2", source_key="stable-policy", process=False)
    outcome = indexer.run_ingestion_job(UUID(bad.body["job_id"]), env.runtime)
    assert outcome == "failed"
    with env.runtime.session_factory() as session:
        doc = repo.get_document(session, env.tenant_a, UUID(good.body["document_id"]))
        version = repo.get_version(session, env.tenant_a, UUID(bad.body["version_id"]))
        job = repo.get_job(session, env.tenant_a, UUID(bad.body["job_id"]))
        assert doc.active_version_id == good_version
        assert version.status == VersionStatus.FAILED.value and version.failure_code == "PARSE_FAILED"
        assert job.state == "FAILED" and job.last_error_code == "PARSE_FAILED"
    # explicit retry resumes and activates once the parser is healthy
    monkeypatch.setattr(indexer, "parse_document", real_parse_document)
    with env.runtime.session_factory() as session:
        auth = env.auth()
        retried = ingestion_service.retry_job(session, auth, UUID(bad.body["job_id"]))
        assert retried["status"] == "QUEUED"
    assert indexer.run_ingestion_job(UUID(bad.body["job_id"]), env.runtime) == "activated"

    # transient failure -> RETRYING + outbox retry event; resume activates
    def transient_parse(*args, **kwargs):
        raise TransientIngestionError("simulated network blip", code="PARSE_TRANSIENT")

    monkeypatch.setattr(indexer, "parse_document", transient_parse)
    transient = upload_and_ingest(env, fixture_name="faq_html", source_key="transient-doc", process=False)
    outcome = indexer.run_ingestion_job(UUID(transient.body["job_id"]), env.runtime)
    assert outcome == "retrying"
    with env.runtime.session_factory() as session:
        job = repo.get_job(session, env.tenant_a, UUID(transient.body["job_id"]))
        assert job.state == "RETRYING" and job.last_error_code == "PARSE_TRANSIENT"
        outbox = session.scalars(select(Outbox).where(Outbox.dedup_key.like(f"ingestion-retry:{job.id}:%"))).all()
        assert len(outbox) == 1
    monkeypatch.setattr(indexer, "parse_document", real_parse_document)
    assert indexer.run_ingestion_job(UUID(transient.body["job_id"]), env.runtime) == "activated"

    # crash after staging before activation: old active version still searchable; rerun is idempotent
    original_complete = indexer.complete_activation

    def no_activate(*args, **kwargs):
        return "fence_lost"

    monkeypatch.setattr(indexer, "complete_activation", no_activate)
    crash = upload_and_ingest(env, fixture_name="policy_v1", source_key="stable-policy", process=False)
    crash_version = UUID(crash.body["version_id"])
    crash_job = UUID(crash.body["job_id"])
    assert indexer.run_ingestion_job(crash_job, env.runtime) == "fence_lost"
    with env.runtime.session_factory() as session:
        doc = repo.get_document(session, env.tenant_a, UUID(good.body["document_id"]))
        version = repo.get_version(session, env.tenant_a, crash_version)
        assert doc.active_version_id != crash_version
        assert version.status == VersionStatus.STAGED.value
        first_points = sorted(c.point_id for c in repo.get_version_chunks(session, env.tenant_a, crash_version))
        assert env.runtime.qdrant.count(env.settings.text_collection, tenant_version_filter(env.tenant_a, [crash_version])) == len(first_points)
        # expire lease so a rerun can claim the job again
        session.execute(update(IngestionJob).where(IngestionJob.id == crash_job).values(lease_expires_at=repo.utcnow() - __import__("datetime").timedelta(seconds=1)))
        session.commit()
    monkeypatch.setattr(indexer, "complete_activation", original_complete)
    assert indexer.run_ingestion_job(crash_job, env.runtime) == "activated"
    with env.runtime.session_factory() as session:
        assert sorted(c.point_id for c in repo.get_version_chunks(session, env.tenant_a, crash_version)) == first_points


def test_scan_ocr_and_structured_table_units(make_env):
    env = make_env(ocr_enabled=True)
    scan = upload_and_ingest(env, fixture_name="scanned_archive")
    assert scan.outcome == "activated"
    with env.runtime.session_factory() as session:
        chunks = repo.get_version_chunks(session, env.tenant_a, UUID(scan.body["version_id"]))
        text = " ".join(c.text for c in chunks).lower()
        assert "annual compliance review" in text and "week 12" in text
        assert repo.get_version(session, env.tenant_a, UUID(scan.body["version_id"])).manifest_key

    battery = upload_and_ingest(env, fixture_name="table_units")
    assert battery.outcome == "activated"
    version_id = UUID(battery.body["version_id"])
    with env.runtime.session_factory() as session:
        auth = env.auth()
        retrieval = RetrievalService(env.runtime)
        snapshot = retrieval.resolve_snapshot(session, auth)
        chunks = repo.get_version_chunks(session, env.tenant_a, version_id)
        table_chunk = next(c for c in chunks if c.modality == "table" and c.artifact_key)
        assert "75 kWh" in table_chunk.text
        with pytest.raises(TableQueryError) as excinfo:
            retrieval.structured_query(
                session, auth, snapshot, table_evidence_id=table_chunk.id, operation="sum", operand_column="Energy"
            )
        assert "Incompatible units" in excinfo.value.message
        evidence, result = retrieval.structured_query(
            session, auth, snapshot, table_evidence_id=table_chunk.id, operation="extract", select_columns=["Pack", "Energy"]
        )
        assert result.operation == "extract" and "Pack A" in result.value
        assert evidence.kind == "table"
