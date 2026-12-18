from __future__ import annotations

from datetime import timedelta
from typing import Any

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from rag.config import Settings
from rag.storage import keys
from rag.storage import repositories as repo
from rag.storage.tables import (
    Chunk,
    Document,
    DocumentGrant,
    DocumentVersion,
    DuplicateCandidate,
    IngestionJob,
    MinhashSignature,
    QueryEvidence,
    QueryRun,
    QueryRunVersion,
    VisualPage,
)

ACTIVE_JOB_STATES = ("QUEUED", "RUNNING", "RETRYING")
STALE_VERSION_GRACE_SECONDS = 3600


def requeue_expired_jobs(session: Session, settings: Settings) -> int:
    now = repo.utcnow()
    jobs = list(
        session.scalars(
            select(IngestionJob).where(
                IngestionJob.state == "RUNNING",
                (IngestionJob.lease_expires_at.is_(None)) | (IngestionJob.lease_expires_at < now),
            )
        )
    )
    count = 0
    for job in jobs:
        job.state = "QUEUED"
        job.lease_owner = None
        job.lease_expires_at = None
        repo.enqueue_outbox(
            session,
            job.tenant_id,
            "ingestion.requested",
            job.id,
            f"reconcile-job:{job.id}:{int(job.fencing_token or 0)}:{int(job.attempts or 0)}",
            {"job_id": str(job.id)},
        )
        count += 1
    session.commit()
    return count


def cleanup_stale_staged_versions(
    session: Session, settings: Settings, qdrant, *, grace_seconds: int = STALE_VERSION_GRACE_SECONDS
) -> int:
    now = repo.utcnow()
    cutoff = now - timedelta(seconds=grace_seconds)
    versions = list(
        session.scalars(
            select(DocumentVersion).where(
                DocumentVersion.status.in_(["RECEIVED", "PROCESSING", "STAGED"]),
                DocumentVersion.created_at < cutoff,
            )
        )
    )
    cleaned = 0
    for version in versions:
        active_job = session.scalar(
            select(IngestionJob.id).where(
                IngestionJob.version_id == version.id,
                IngestionJob.state.in_(ACTIVE_JOB_STATES),
            )
        )
        if active_job is not None:
            continue
        version.status = "CANCELLED"
        version.failure_code = "STALE_STAGED"
        document = repo.get_document(session, version.tenant_id, version.document_id)
        if document is not None and document.desired_version_id == version.id:
            document.desired_version_id = None
        try:
            qdrant.delete_version(version.tenant_id, version.id)
        except Exception:
            pass
        cleaned += 1
    session.commit()
    return cleaned


def purge_expired(
    session: Session, settings: Settings, qdrant, store, *, retention_days: int | None = None
) -> dict[str, int]:
    retention = retention_days if retention_days is not None else settings.retention_days
    cutoff = repo.utcnow() - timedelta(days=retention)
    counts = {"runs": 0, "versions": 0, "documents": 0, "blobs": 0}

    stale_runs = list(session.scalars(select(QueryRun).where(QueryRun.created_at < cutoff)))
    for run in stale_runs:
        session.execute(delete(QueryRunVersion).where(QueryRunVersion.run_id == run.id))
        session.execute(delete(QueryEvidence).where(QueryEvidence.run_id == run.id))
        session.delete(run)
        counts["runs"] += 1
    session.commit()

    candidates = list(
        session.scalars(
            select(DocumentVersion).where(
                
                    ((DocumentVersion.status == "SUPERSEDED") & (DocumentVersion.superseded_at < cutoff))
                    | ((DocumentVersion.status == "CANCELLED") & (DocumentVersion.created_at < cutoff))
                
            )
        )
    )
    for version in candidates:
        referenced_versions = session.scalar(
            select(QueryRunVersion.version_id).where(QueryRunVersion.version_id == version.id).limit(1)
        )
        referenced_evidence = session.scalar(
            select(QueryEvidence.evidence_id).where(QueryEvidence.version_id == version.id).limit(1)
        )
        if referenced_versions is not None or referenced_evidence is not None:
            continue
        try:
            qdrant.delete_version(version.tenant_id, version.id)
        except Exception:
            pass
        try:
            store.delete_prefix(keys.version_manifest_key(version.tenant_id, version.id).rsplit("/", 1)[0] + "/")
        except Exception:
            pass
        session.execute(delete(Chunk).where(Chunk.version_id == version.id))
        session.execute(delete(VisualPage).where(VisualPage.version_id == version.id))
        session.execute(delete(MinhashSignature).where(MinhashSignature.version_id == version.id))
        session.execute(delete(DuplicateCandidate).where(DuplicateCandidate.version_id == version.id))
        session.execute(delete(DuplicateCandidate).where(DuplicateCandidate.candidate_version_id == version.id))
        session.execute(
            update(DocumentVersion).where(DocumentVersion.predecessor_version_id == version.id).values(predecessor_version_id=None)
        )
        document = session.get(Document, version.document_id)
        if document is not None and document.active_version_id == version.id:
            document.active_version_id = None
        if document is not None and document.desired_version_id == version.id:
            document.desired_version_id = None
        blob_id = version.blob_id
        session.delete(version)
        counts["versions"] += 1
        session.flush()

        remaining_versions = session.scalar(
            select(DocumentVersion.id).where(DocumentVersion.blob_id == blob_id).limit(1)
        )
        if remaining_versions is None:
            blob = repo.get_blob(session, version.tenant_id, blob_id)
            if blob is not None and blob.state == "ready":
                try:
                    store.delete(blob.object_key)
                    store.delete_prefix(f"tenants/{version.tenant_id}/parse/{blob.sha256}/")
                except Exception:
                    pass
                session.execute(
                    delete(DocumentVersion).where(DocumentVersion.blob_id == blob_id, DocumentVersion.id == version.id)
                )
                session.delete(blob)
                counts["blobs"] += 1

        if document is not None and document.lifecycle == "deleted":
            any_versions = session.scalar(
                select(DocumentVersion.id).where(DocumentVersion.document_id == document.id).limit(1)
            )
            if any_versions is None:
                session.execute(delete(DocumentGrant).where(DocumentGrant.document_id == document.id))
                session.delete(document)
                counts["documents"] += 1
    session.commit()
    return counts


def reconcile_all(runtime) -> dict[str, Any]:
    settings = runtime.settings
    session = runtime.session_factory()
    try:
        summary: dict[str, Any] = {}
        summary["requeued_jobs"] = requeue_expired_jobs(session, settings)
        summary["cleaned_staged"] = cleanup_stale_staged_versions(session, settings, runtime.qdrant)
        summary["purged"] = purge_expired(session, settings, runtime.qdrant, runtime.store)
        return summary
    finally:
        session.close()
