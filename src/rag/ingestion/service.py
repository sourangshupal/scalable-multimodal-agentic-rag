from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import text
from sqlalchemy.orm import Session

from rag.config import Settings, canonical_hash, compute_fingerprints
from rag.domain.errors import (
    ConflictError,
    ForbiddenError,
    NotFoundError,
    UnavailableError,
)
from rag.domain.models import (
    AuthContext,
    Evidence,  # noqa: F401
    JobState,
    Permission,
    VersionStatus,
)
from rag.security import grants
from rag.security.upload import ValidatedUpload
from rag.storage import keys
from rag.storage import repositories as repo


@dataclass(frozen=True)
class UploadAdmission:
    status_code: int
    body: dict[str, Any]


def _advisory_lock(session: Session, key: str) -> None:
    session.execute(text("SELECT pg_advisory_xact_lock(hashtext(:key))"), {"key": key})


def _upload_digest(valid: ValidatedUpload, title: str, source_key: str | None, document_id: UUID | None, expected_active_version_id: UUID | None) -> str:
    return canonical_hash(
        {
            "scope": "document_upload",
            "sha256": valid.sha256,
            "size": valid.size_bytes,
            "mime": valid.mime_type,
            "title": title,
            "source_key": source_key,
            "document_id": str(document_id) if document_id else None,
            "expected_active_version_id": str(expected_active_version_id) if expected_active_version_id else None,
        }
    )


def _store_source(store, tenant_id: UUID, valid: ValidatedUpload) -> str:
    key = keys.blob_key(tenant_id, valid.sha256)
    try:
        if not store.exists(key):
            store.put_file(key, str(valid.path), valid.mime_type)
    except Exception as exc:  # noqa: BLE001
        raise UnavailableError(f"Object store unavailable: {type(exc).__name__}") from exc
    return key


def _upload_response(document_id: UUID, version_id: UUID, job_id: UUID | None, status: str, exact_reuse: bool) -> dict[str, Any]:
    return {
        "document_id": str(document_id),
        "version_id": str(version_id),
        "job_id": str(job_id) if job_id else None,
        "status": status,
        "exact_reuse": exact_reuse,
    }


def admit_upload(
    session: Session,
    settings: Settings,
    store,
    auth: AuthContext,
    valid: ValidatedUpload,
    *,
    title: str,
    source_key: str | None = None,
    idempotency_key: str | None = None,
    document_id: UUID | None = None,
    expected_active_version_id: UUID | None = None,
    doc_metadata: dict[str, Any] | None = None,
) -> UploadAdmission:
    tenant_id = auth.tenant_id
    fingerprints = compute_fingerprints(settings)
    digest = _upload_digest(valid, title, source_key, document_id, expected_active_version_id)

    if idempotency_key:
        existing_record = repo.get_idempotency_record(session, tenant_id, "document_upload", idempotency_key)
        if existing_record is not None:
            if existing_record.request_digest != digest:
                raise ConflictError("Idempotency-Key was reused with a different request", code="IDEMPOTENCY_CONFLICT")
            locator = existing_record.response_locator
            return UploadAdmission(status_code=int(locator.get("status_code", 202)), body=dict(locator.get("body", {})))

    created_new_document = False
    if document_id is None:
        resolved_source_key = source_key or str(uuid4())
        _advisory_lock(session, f"{tenant_id}:source:{resolved_source_key}")
        document = repo.find_document_by_source_key(session, tenant_id, resolved_source_key)
        if document is None:
            document = repo.create_document(
                session,
                tenant_id,
                resolved_source_key,
                title or resolved_source_key,
                valid.mime_type,
                doc_metadata=doc_metadata,
            )
            repo.grant_owner(session, tenant_id, document.id, auth.principal_id)
            created_new_document = True
            session.flush()
        else:
            if document.lifecycle != "active":
                raise ConflictError("Document with this source_key is deleted; use a new source_key", code="DOCUMENT_DELETED")
    else:
        document = repo.lock_document(session, tenant_id, document_id)
        if document is None or not grants.has_permission(session, auth, document.id, Permission.MANAGE):
            raise NotFoundError("Document not found")
        if document.lifecycle != "active":
            raise ConflictError("Document is deleted", code="DOCUMENT_DELETED")
        if expected_active_version_id is not None and document.active_version_id != expected_active_version_id:
            raise ConflictError("Active version changed; refresh and retry", code="VERSION_CONFLICT")

    object_key = _store_source(store, tenant_id, valid)
    blob = repo.find_blob(session, tenant_id, valid.sha256)
    if blob is None:
        blob = repo.create_blob_if_absent(
            session, tenant_id, valid.sha256, valid.size_bytes, object_key, valid.mime_type, state="ready"
        )
    session.flush()

    if not created_new_document:
        matching_versions = [
            v
            for v in repo.list_versions(session, tenant_id, document.id)
            if v.blob_id == blob.id
            and v.parser_fp == fingerprints.parser
            and v.chunker_fp == fingerprints.chunker
            and v.index_fp == fingerprints.index
        ]
        matching_versions.sort(key=lambda v: v.version_no, reverse=True)
        if matching_versions:
            candidate_version = matching_versions[0]
            job = repo.get_job_for_version(session, tenant_id, candidate_version.id)
            if candidate_version.status == VersionStatus.READY.value:
                admission = UploadAdmission(
                    status_code=200,
                    body=_upload_response(document.id, candidate_version.id, job.id if job else None, candidate_version.status, True),
                )
                return _finish_idempotency(session, tenant_id, idempotency_key, digest, admission)
            if candidate_version.status in (
                VersionStatus.RECEIVED.value,
                VersionStatus.PROCESSING.value,
                VersionStatus.STAGED.value,
            ) and job is not None and job.state in (
                JobState.QUEUED.value,
                JobState.RUNNING.value,
                JobState.RETRYING.value,
            ):
                admission = UploadAdmission(
                    status_code=202,
                    body=_upload_response(document.id, candidate_version.id, job.id, job.state, True),
                )
                return _finish_idempotency(session, tenant_id, idempotency_key, digest, admission)
            if candidate_version.status == VersionStatus.FAILED.value:
                admission = UploadAdmission(
                    status_code=200,
                    body=_upload_response(document.id, candidate_version.id, job.id if job else None, candidate_version.status, True),
                )
                return _finish_idempotency(session, tenant_id, idempotency_key, digest, admission)

    version_no = repo.allocate_version_no(session, document)
    version = repo.create_version(
        session,
        tenant_id,
        document.id,
        version_no,
        blob.id,
        fingerprints.parser,
        fingerprints.chunker,
        fingerprints.index,
        predecessor_version_id=document.active_version_id,
    )
    document.desired_version_id = version.id
    job = repo.create_job(session, tenant_id, document.id, version.id, f"upload:{document.id}:{version.id}")
    repo.enqueue_outbox(
        session,
        tenant_id,
        "ingestion.requested",
        job.id,
        f"ingestion:{job.id}",
        {"job_id": str(job.id)},
    )
    admission = UploadAdmission(
        status_code=202,
        body=_upload_response(document.id, version.id, job.id, JobState.QUEUED.value, False),
    )
    return _finish_idempotency(session, tenant_id, idempotency_key, digest, admission)


def _finish_idempotency(
    session: Session, tenant_id: UUID, idempotency_key: str | None, digest: str, admission: UploadAdmission
) -> UploadAdmission:
    if idempotency_key:
        record = repo.create_idempotency_record_if_absent(
            session,
            tenant_id,
            "document_upload",
            idempotency_key,
            digest,
            {"status_code": admission.status_code, "body": admission.body},
        )
        if record.request_digest != digest:
            session.rollback()
            raise ConflictError("Idempotency-Key was reused with a different request", code="IDEMPOTENCY_CONFLICT")
        if record.response_locator != {"status_code": admission.status_code, "body": admission.body}:
            stored = record.response_locator
            session.commit()
            return UploadAdmission(status_code=int(stored.get("status_code", 202)), body=dict(stored.get("body", {})))
    session.commit()
    return admission


def retry_job(session: Session, auth: AuthContext, job_id: UUID) -> dict[str, Any]:
    job = repo.get_job(session, auth.tenant_id, job_id, for_update=True)
    if job is None:
        raise NotFoundError("Job not found")
    document = repo.get_document(session, auth.tenant_id, job.document_id)
    if document is None or not grants.has_permission(session, auth, document.id, Permission.MANAGE):
        raise NotFoundError("Job not found")
    if job.state not in (JobState.FAILED.value, JobState.RETRYING.value):
        raise ConflictError("Job is not retryable in its current state", code="JOB_NOT_RETRYABLE")
    if document.lifecycle != "active":
        raise ConflictError("Document is deleted", code="DOCUMENT_DELETED")
    version = repo.get_version(session, auth.tenant_id, job.version_id, for_update=True)
    if version is not None and version.status == VersionStatus.READY.value and document.active_version_id == version.id:
        raise ConflictError("Version is already active", code="JOB_ALREADY_ACTIVATED")
    now = repo.utcnow()
    job.state = JobState.QUEUED.value
    job.stage = "fingerprint"
    job.attempts = 0
    job.lease_owner = None
    job.lease_expires_at = None
    job.last_error_code = None
    job.finished_at = None
    if version is not None and version.status not in (VersionStatus.READY.value, VersionStatus.SUPERSEDED.value):
        version.status = VersionStatus.RECEIVED.value
        version.failure_code = None
    document.desired_version_id = job.version_id
    document.updated_at = now
    session.flush()
    repo.enqueue_outbox(
        session,
        auth.tenant_id,
        "ingestion.requested",
        job.id,
        f"job-retry:{job.id}:{uuid4().hex}",
        {"job_id": str(job.id)},
    )
    session.commit()
    return {"job_id": str(job.id), "status": JobState.QUEUED.value}


def cancel_job(session: Session, auth: AuthContext, job_id: UUID) -> dict[str, Any]:
    job = repo.get_job(session, auth.tenant_id, job_id, for_update=True)
    if job is None:
        raise NotFoundError("Job not found")
    document = repo.get_document(session, auth.tenant_id, job.document_id)
    if document is None or not grants.has_permission(session, auth, document.id, Permission.MANAGE):
        raise NotFoundError("Job not found")
    version = repo.get_version(session, auth.tenant_id, job.version_id, for_update=True)
    if job.state == JobState.SUCCEEDED.value or (
        version is not None and version.status == VersionStatus.READY.value
    ):
        raise ConflictError("Job already completed or activated", code="JOB_ALREADY_ACTIVATED")
    if job.state in (JobState.CANCELLED.value,):
        session.commit()
        return {"job_id": str(job.id), "status": JobState.CANCELLED.value}
    now = repo.utcnow()
    job.state = JobState.CANCELLED.value
    job.lease_owner = None
    job.lease_expires_at = None
    job.finished_at = now
    if version is not None and version.status in (
        VersionStatus.RECEIVED.value,
        VersionStatus.PROCESSING.value,
        VersionStatus.STAGED.value,
    ):
        version.status = VersionStatus.CANCELLED.value
        version.failure_code = "CANCELLED"
    session.commit()
    return {"job_id": str(job.id), "status": JobState.CANCELLED.value}


def delete_document(session: Session, auth: AuthContext, document_id: UUID) -> dict[str, Any]:
    document = repo.lock_document(session, auth.tenant_id, document_id)
    if document is None:
        raise NotFoundError("Document not found")
    if not grants.has_permission(session, auth, document.id, Permission.READ):
        raise NotFoundError("Document not found")
    if not grants.has_permission(session, auth, document.id, Permission.MANAGE):
        raise ForbiddenError("Manage permission required to delete this document")
    repo.revoke_document(session, document)
    now = repo.utcnow()
    for job in repo.list_jobs_for_document(session, auth.tenant_id, document.id):
        if job.state in (JobState.QUEUED.value, JobState.RUNNING.value, JobState.RETRYING.value):
            job.state = JobState.CANCELLED.value
            job.lease_owner = None
            job.lease_expires_at = None
            job.finished_at = now
    for version in repo.list_versions(session, auth.tenant_id, document.id):
        if version.status in (VersionStatus.RECEIVED.value, VersionStatus.PROCESSING.value, VersionStatus.STAGED.value):
            version.status = VersionStatus.CANCELLED.value
            version.failure_code = "DOCUMENT_DELETED"
    repo.enqueue_outbox(
        session,
        auth.tenant_id,
        "document.cleanup",
        document.id,
        f"document-cleanup:{document.id}:{uuid4().hex}",
        {"document_id": str(document.id)},
    )
    session.commit()
    return {"document_id": str(document.id), "status": "deleted"}


def version_diff(
    session: Session, auth: AuthContext, document_id: UUID, version_id: UUID, against_version_id: UUID
) -> dict[str, Any]:
    document = grants.authorize_document(session, auth, document_id, Permission.READ)
    if document is None:
        raise NotFoundError("Document not found")
    version = repo.get_version(session, auth.tenant_id, version_id)
    against = repo.get_version(session, auth.tenant_id, against_version_id)
    if version is None or against is None or version.document_id != document_id or against.document_id != document_id:
        raise NotFoundError("Version not found")
    new_chunks = repo.get_version_chunks(session, auth.tenant_id, version_id)
    old_chunks = repo.get_version_chunks(session, auth.tenant_id, against_version_id)

    from collections import Counter

    old_counts = Counter(chunk.content_hash for chunk in old_chunks)
    new_counts = Counter(chunk.content_hash for chunk in new_chunks)
    remaining_old = Counter(old_counts)
    added = []
    for chunk in new_chunks:
        if remaining_old[chunk.content_hash] > 0:
            remaining_old[chunk.content_hash] -= 1
        else:
            added.append(_chunk_summary(chunk))
    remaining_new = Counter(new_counts)
    removed = []
    for chunk in old_chunks:
        if remaining_new[chunk.content_hash] > 0:
            remaining_new[chunk.content_hash] -= 1
        else:
            removed.append(_chunk_summary(chunk))
    old_inputs = {chunk.embedding_input_hash for chunk in old_chunks}
    reused_inputs = sum(1 for chunk in new_chunks if chunk.embedding_input_hash in old_inputs)

    new_pages = repo.list_visual_pages(session, auth.tenant_id, version_id)
    old_pages = repo.list_visual_pages(session, auth.tenant_id, against_version_id)
    old_page_hashes = {page.image_sha256 for page in old_pages}
    new_page_hashes = {page.image_sha256 for page in new_pages}
    added_pages = [
        {"page_no": page.page_no, "image_sha256": page.image_sha256, "image_key": page.image_key}
        for page in new_pages
        if page.image_sha256 not in old_page_hashes
    ]
    removed_pages = [
        {"page_no": page.page_no, "image_sha256": page.image_sha256, "image_key": page.image_key}
        for page in old_pages
        if page.image_sha256 not in new_page_hashes
    ]
    return {
        "version_id": str(version_id),
        "against_version_id": str(against_version_id),
        "counts": {
            "new_chunks": len(new_chunks),
            "old_chunks": len(old_chunks),
            "added": len(added),
            "removed": len(removed),
            "unchanged": len(new_chunks) - len(added),
            "reused_embedding_inputs": reused_inputs,
            "added_visual_pages": len(added_pages),
            "removed_visual_pages": len(removed_pages),
        },
        "added_chunks": added,
        "removed_chunks": removed,
        "added_visual_pages": added_pages,
        "removed_visual_pages": removed_pages,
    }


def _chunk_summary(chunk) -> dict[str, Any]:
    return {
        "chunk_id": str(chunk.id),
        "modality": chunk.modality,
        "content_hash": chunk.content_hash,
        "embedding_input_hash": chunk.embedding_input_hash,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "artifact_key": chunk.artifact_key,
        "section_path": chunk.section_path,
    }


def list_duplicate_candidates(session: Session, auth: AuthContext, document_id: UUID, version_id: UUID) -> list[dict[str, Any]]:
    document = grants.authorize_document(session, auth, document_id, Permission.READ)
    if document is None:
        raise NotFoundError("Document not found")
    version = repo.get_version(session, auth.tenant_id, version_id)
    if version is None or version.document_id != document.id:
        raise NotFoundError("Version not found")
    results: list[dict[str, Any]] = []
    for candidate in repo.list_duplicate_candidates(session, auth.tenant_id, version_id):
        candidate_version = repo.get_version(session, auth.tenant_id, candidate.candidate_version_id)
        if candidate_version is None:
            continue
        candidate_document = repo.get_document(session, auth.tenant_id, candidate_version.document_id)
        if candidate_document is None or candidate_document.lifecycle != "active":
            continue
        if not grants.has_permission(session, auth, candidate_document.id, Permission.READ):
            continue
        results.append(
            {
                "candidate_version_id": str(candidate_version.id),
                "candidate_document_id": str(candidate_document.id),
                "candidate_document_title": candidate_document.title,
                "candidate_version_no": candidate_version.version_no,
                "estimated_jaccard": candidate.estimated_jaccard,
                "confirmed_jaccard": candidate.confirmed_jaccard,
                "review_status": candidate.review_status,
            }
        )
    return results
