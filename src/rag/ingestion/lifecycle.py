from __future__ import annotations

from datetime import timedelta
from uuid import UUID

from sqlalchemy.orm import Session

from rag.domain.models import JobState, VersionStatus
from rag.storage import repositories as repo


def mark_version_processing(session: Session, tenant_id: UUID, version_id: UUID) -> None:
    version = repo.get_version(session, tenant_id, version_id)
    if version is not None and version.status in (VersionStatus.RECEIVED.value,):
        version.status = VersionStatus.PROCESSING.value
        session.commit()


def complete_activation(
    session: Session,
    tenant_id: UUID,
    document_id: UUID,
    version_id: UUID,
    job_id: UUID,
    worker_id: str,
    fencing_token: int,
    *,
    manifest_key: str,
    expected_text_points: int,
    expected_visual_points: int,
    visual_status: str,
    metrics: dict | None = None,
) -> str:
    now = repo.utcnow()
    document = repo.lock_document(session, tenant_id, document_id)
    job = repo.get_job(session, tenant_id, job_id, for_update=True)
    version = repo.get_version(session, tenant_id, version_id, for_update=True)
    if document is None or job is None or version is None:
        session.rollback()
        return "missing"
    if (
        job.state != JobState.RUNNING.value
        or job.lease_owner != worker_id
        or int(job.fencing_token) != int(fencing_token)
        or (job.lease_expires_at is not None and job.lease_expires_at < now)
    ):
        session.rollback()
        return "fence_lost"

    if document.lifecycle != "active":
        version.status = VersionStatus.CANCELLED.value
        version.failure_code = "DOCUMENT_DELETED"
        job.state = JobState.CANCELLED.value
        job.finished_at = now
        job.lease_owner = None
        job.lease_expires_at = None
        session.commit()
        return "cancelled"

    if document.desired_version_id != version_id:
        version.status = VersionStatus.SUPERSEDED.value
        version.failure_code = "NOT_DESIRED"
        job.state = JobState.SUCCEEDED.value
        job.finished_at = now
        job.lease_owner = None
        job.lease_expires_at = None
        metrics = dict(job.metrics or {})
        metrics["activation"] = "skipped_not_desired"
        job.metrics = metrics
        session.commit()
        return "not_desired"

    if document.active_version_id and document.active_version_id != version_id:
        previous = repo.get_version(session, tenant_id, document.active_version_id, for_update=True)
        if previous is not None and previous.status == VersionStatus.READY.value:
            previous.status = VersionStatus.SUPERSEDED.value
            previous.superseded_at = now

    version.status = VersionStatus.READY.value
    version.activated_at = now
    version.indexed_at = version.indexed_at or now
    version.manifest_key = manifest_key
    version.expected_text_points = expected_text_points
    version.expected_visual_points = expected_visual_points
    version.visual_status = visual_status
    version.failure_code = None
    document.active_version_id = version.id
    document.updated_at = now
    job.state = JobState.SUCCEEDED.value
    job.stage = "activate"
    job.finished_at = now
    job.lease_owner = None
    job.lease_expires_at = None
    job.metrics = {**(job.metrics or {}), **(metrics or {}), "activation": "activated"}
    repo.enqueue_outbox(
        session,
        tenant_id,
        "version.activated",
        version.id,
        f"version-activated:{version.id}",
        {"version_id": str(version.id), "document_id": str(document.id)},
    )
    session.commit()
    return "activated"


def fail_job(
    session: Session,
    tenant_id: UUID,
    job_id: UUID,
    worker_id: str,
    fencing_token: int,
    *,
    code: str,
    retryable: bool,
    retry_max: int,
    backoff_base_seconds: float = 2.0,
    metrics: dict | None = None,
) -> str:
    now = repo.utcnow()
    job = repo.get_job(session, tenant_id, job_id, for_update=True)
    if job is None:
        session.rollback()
        return "missing"
    if job.state != JobState.RUNNING.value or job.lease_owner != worker_id or int(job.fencing_token) != int(fencing_token):
        session.rollback()
        return "fence_lost"
    version = repo.get_version(session, tenant_id, job.version_id, for_update=True)
    attempts = int(job.attempts or 0)
    if retryable and attempts < retry_max:
        job.state = JobState.RETRYING.value
        job.last_error_code = code
        job.lease_owner = None
        job.lease_expires_at = None
        if version is not None and version.status not in (
            VersionStatus.READY.value,
            VersionStatus.SUPERSEDED.value,
            VersionStatus.CANCELLED.value,
        ):
            version.failure_code = code
        delay = backoff_base_seconds * (2 ** max(0, attempts - 1))
        repo.enqueue_outbox(
            session,
            tenant_id,
            "ingestion.requested",
            job.id,
            f"ingestion-retry:{job.id}:{attempts + 1}",
            {"job_id": str(job.id)},
            available_at=now + timedelta(seconds=delay),
        )
        session.commit()
        return "retrying"

    job.state = JobState.FAILED.value
    job.last_error_code = code
    job.finished_at = now
    job.lease_owner = None
    job.lease_expires_at = None
    if metrics:
        job.metrics = {**(job.metrics or {}), **metrics}
    if version is not None and version.status not in (
        VersionStatus.READY.value,
        VersionStatus.SUPERSEDED.value,
        VersionStatus.CANCELLED.value,
    ):
        version.status = VersionStatus.FAILED.value
        version.failure_code = code
    session.commit()
    return "failed"
