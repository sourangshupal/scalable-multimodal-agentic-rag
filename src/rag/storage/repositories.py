from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from rag.domain.models import Evidence, JobStage, JobState, VersionStatus
from rag.storage.tables import (
    Blob,
    Chunk,
    Document,
    DocumentGrant,
    DocumentVersion,
    DuplicateCandidate,
    EmbeddingCache,
    IdempotencyRecord,
    IngestionJob,
    MinhashSignature,
    Outbox,
    ParseArtifact,
    Principal,
    QueryEvidence,
    QueryRun,
    QueryRunVersion,
    SchemaGeneration,
    Tenant,
    VisualPage,
)


def utcnow() -> datetime:
    return datetime.now(UTC)


def upsert_tenant(session: Session, tenant_id: UUID, name: str = "default") -> Tenant:
    stmt = (
        pg_insert(Tenant)
        .values(id=tenant_id, name=name)
        .on_conflict_do_nothing(index_elements=["id"])
        .returning(Tenant.id)
    )
    session.execute(stmt)
    session.flush()
    tenant = session.get(Tenant, tenant_id)
    assert tenant is not None
    return tenant


def get_or_create_principal(session: Session, tenant_id: UUID, subject: str, role: str = "member") -> Principal:
    existing = get_principal(session, tenant_id, subject)
    if existing is not None:
        return existing
    stmt = (
        pg_insert(Principal)
        .values(id=_new_uuid(), tenant_id=tenant_id, subject=subject, role=role)
        .on_conflict_do_nothing(index_elements=["tenant_id", "subject"])
        .returning(Principal.id)
    )
    session.execute(stmt)
    session.flush()
    principal = get_principal(session, tenant_id, subject)
    assert principal is not None
    return principal


def _new_uuid():
    import uuid

    return uuid.uuid4()


def get_principal(session: Session, tenant_id: UUID, subject: str) -> Principal | None:
    return session.scalar(select(Principal).where(Principal.tenant_id == tenant_id, Principal.subject == subject))


# --- documents ---


def find_document_by_source_key(session: Session, tenant_id: UUID, source_key: str) -> Document | None:
    return session.scalar(
        select(Document).where(Document.tenant_id == tenant_id, Document.source_key == source_key)
    )


def get_document(session: Session, tenant_id: UUID, document_id: UUID, *, for_update: bool = False) -> Document | None:
    stmt = select(Document).where(Document.tenant_id == tenant_id, Document.id == document_id)
    if for_update:
        stmt = stmt.with_for_update()
    return session.scalar(stmt)


def lock_document(session: Session, tenant_id: UUID, document_id: UUID) -> Document | None:
    return get_document(session, tenant_id, document_id, for_update=True)


def list_documents(
    session: Session, tenant_id: UUID, document_ids: Iterable[UUID] | None = None, lifecycle: str | None = None
) -> list[Document]:
    stmt = select(Document).where(Document.tenant_id == tenant_id)
    if document_ids is not None:
        ids = list(document_ids)
        if not ids:
            return []
        stmt = stmt.where(Document.id.in_(ids))
    if lifecycle is not None:
        stmt = stmt.where(Document.lifecycle == lifecycle)
    return list(session.scalars(stmt.order_by(Document.created_at)))


def create_document(
    session: Session,
    tenant_id: UUID,
    source_key: str,
    title: str,
    mime_type: str,
    *,
    doc_metadata: dict[str, Any] | None = None,
) -> Document:
    document = Document(
        id=_new_uuid(),
        tenant_id=tenant_id,
        source_key=source_key,
        title=title,
        mime_type=mime_type,
        doc_metadata=dict(doc_metadata or {}),
        lifecycle="active",
        next_version=1,
    )
    session.add(document)
    session.flush()
    return document


def allocate_version_no(session: Session, document: Document) -> int:
    version_no = document.next_version
    document.next_version = version_no + 1
    session.flush()
    return version_no


def revoke_document(session: Session, document: Document, now: datetime | None = None) -> None:
    now = now or utcnow()
    document.lifecycle = "deleted"
    document.deleted_at = now
    document.desired_version_id = None
    session.flush()


# --- grants ---


def create_grant(
    session: Session,
    tenant_id: UUID,
    document_id: UUID,
    principal_id: UUID,
    permission: str,
) -> None:
    stmt = (
        pg_insert(DocumentGrant)
        .values(
            id=_new_uuid(),
            tenant_id=tenant_id,
            document_id=document_id,
            principal_id=principal_id,
            permission=permission,
        )
        .on_conflict_do_nothing(index_elements=["document_id", "principal_id", "permission"])
    )
    session.execute(stmt)
    session.flush()


def grant_owner(session: Session, tenant_id: UUID, document_id: UUID, principal_id: UUID) -> None:
    create_grant(session, tenant_id, document_id, principal_id, "read")
    create_grant(session, tenant_id, document_id, principal_id, "manage")


# --- blobs ---


def find_blob(session: Session, tenant_id: UUID, sha256: str) -> Blob | None:
    return session.scalar(select(Blob).where(Blob.tenant_id == tenant_id, Blob.sha256 == sha256))


def get_blob(session: Session, tenant_id: UUID, blob_id: UUID) -> Blob | None:
    return session.scalar(select(Blob).where(Blob.tenant_id == tenant_id, Blob.id == blob_id))


def create_blob_if_absent(
    session: Session,
    tenant_id: UUID,
    sha256: str,
    byte_size: int,
    object_key: str,
    mime_type: str,
    state: str = "ready",
) -> Blob:
    stmt = (
        pg_insert(Blob)
        .values(
            id=_new_uuid(),
            tenant_id=tenant_id,
            sha256=sha256,
            byte_size=byte_size,
            object_key=object_key,
            mime_type=mime_type,
            state=state,
        )
        .on_conflict_do_nothing(index_elements=["tenant_id", "sha256"])
    )
    session.execute(stmt)
    session.flush()
    blob = find_blob(session, tenant_id, sha256)
    assert blob is not None
    return blob


# --- document versions ---


def create_version(
    session: Session,
    tenant_id: UUID,
    document_id: UUID,
    version_no: int,
    blob_id: UUID,
    parser_fp: str,
    chunker_fp: str,
    index_fp: str,
    predecessor_version_id: UUID | None = None,
) -> DocumentVersion:
    version = DocumentVersion(
        id=_new_uuid(),
        tenant_id=tenant_id,
        document_id=document_id,
        version_no=version_no,
        blob_id=blob_id,
        parser_fp=parser_fp,
        chunker_fp=chunker_fp,
        index_fp=index_fp,
        status=VersionStatus.RECEIVED.value,
        predecessor_version_id=predecessor_version_id,
    )
    session.add(version)
    session.flush()
    return version


def get_version(session: Session, tenant_id: UUID, version_id: UUID, *, for_update: bool = False) -> DocumentVersion | None:
    stmt = select(DocumentVersion).where(DocumentVersion.tenant_id == tenant_id, DocumentVersion.id == version_id)
    if for_update:
        stmt = stmt.with_for_update()
    return session.scalar(stmt)


def list_versions(session: Session, tenant_id: UUID, document_id: UUID) -> list[DocumentVersion]:
    return list(
        session.scalars(
            select(DocumentVersion)
            .where(DocumentVersion.tenant_id == tenant_id, DocumentVersion.document_id == document_id)
            .order_by(DocumentVersion.version_no)
        )
    )


# --- parse artifacts ---


def get_parse_artifact(session: Session, tenant_id: UUID, blob_id: UUID, parser_fp: str) -> ParseArtifact | None:
    return session.scalar(
        select(ParseArtifact).where(
            ParseArtifact.tenant_id == tenant_id,
            ParseArtifact.blob_id == blob_id,
            ParseArtifact.parser_fp == parser_fp,
        )
    )


def create_parse_artifact_if_absent(
    session: Session,
    tenant_id: UUID,
    blob_id: UUID,
    parser_fp: str,
    docling_json_key: str,
    normalized_text_key: str,
    manifest_key: str,
    status: str = "ready",
) -> tuple[ParseArtifact, bool]:
    stmt = (
        pg_insert(ParseArtifact)
        .values(
            id=_new_uuid(),
            tenant_id=tenant_id,
            blob_id=blob_id,
            parser_fp=parser_fp,
            docling_json_key=docling_json_key,
            normalized_text_key=normalized_text_key,
            manifest_key=manifest_key,
            status=status,
        )
        .on_conflict_do_nothing(index_elements=["tenant_id", "blob_id", "parser_fp"])
        .returning(ParseArtifact.id)
    )
    created_id = session.execute(stmt).scalar_one_or_none()
    session.flush()
    artifact = get_parse_artifact(session, tenant_id, blob_id, parser_fp)
    assert artifact is not None
    return artifact, created_id is not None


# --- minhash / duplicate candidates ---


def upsert_minhash_signature(
    session: Session,
    tenant_id: UUID,
    version_id: UUID,
    scheme_fp: str,
    signature: bytes,
    shingle_count: int,
    normalized_hash: str,
) -> None:
    stmt = (
        pg_insert(MinhashSignature)
        .values(
            tenant_id=tenant_id,
            version_id=version_id,
            scheme_fp=scheme_fp,
            signature=signature,
            shingle_count=shingle_count,
            normalized_hash=normalized_hash,
        )
        .on_conflict_do_update(
            index_elements=["version_id", "scheme_fp"],
            set_={"signature": signature, "shingle_count": shingle_count, "normalized_hash": normalized_hash},
        )
    )
    session.execute(stmt)
    session.flush()


def get_minhash_signature(session: Session, tenant_id: UUID, version_id: UUID, scheme_fp: str) -> MinhashSignature | None:
    return session.scalar(
        select(MinhashSignature).where(
            MinhashSignature.tenant_id == tenant_id,
            MinhashSignature.version_id == version_id,
            MinhashSignature.scheme_fp == scheme_fp,
        )
    )


def list_minhash_signatures(session: Session, tenant_id: UUID, scheme_fp: str) -> list[MinhashSignature]:
    return list(
        session.scalars(
            select(MinhashSignature).where(
                MinhashSignature.tenant_id == tenant_id, MinhashSignature.scheme_fp == scheme_fp
            )
        )
    )


def upsert_duplicate_candidate(
    session: Session,
    tenant_id: UUID,
    version_id: UUID,
    candidate_version_id: UUID,
    scheme_fp: str,
    estimated_jaccard: float,
) -> None:
    stmt = (
        pg_insert(DuplicateCandidate)
        .values(
            tenant_id=tenant_id,
            version_id=version_id,
            candidate_version_id=candidate_version_id,
            scheme_fp=scheme_fp,
            estimated_jaccard=estimated_jaccard,
            review_status="pending",
        )
        .on_conflict_do_nothing(index_elements=["version_id", "candidate_version_id", "scheme_fp"])
    )
    session.execute(stmt)
    session.flush()


def list_duplicate_candidates(session: Session, tenant_id: UUID, version_id: UUID) -> list[DuplicateCandidate]:
    return list(
        session.scalars(
            select(DuplicateCandidate).where(
                DuplicateCandidate.tenant_id == tenant_id,
                DuplicateCandidate.version_id == version_id,
            )
        )
    )


# --- chunks / visual pages ---


def replace_chunks(session: Session, tenant_id: UUID, version_id: UUID, rows: list[dict[str, Any]]) -> None:
    from sqlalchemy import delete

    session.execute(delete(Chunk).where(Chunk.tenant_id == tenant_id, Chunk.version_id == version_id))
    for row in rows:
        session.add(Chunk(**row))
    session.flush()


def get_chunks_by_point_ids(
    session: Session, tenant_id: UUID, version_id: UUID, point_ids: Iterable[UUID]
) -> dict[UUID, Chunk]:
    ids = list(point_ids)
    if not ids:
        return {}
    rows = session.scalars(
        select(Chunk).where(
            Chunk.tenant_id == tenant_id, Chunk.version_id == version_id, Chunk.point_id.in_(ids)
        )
    )
    return {row.point_id: row for row in rows}


def get_chunk_by_id(session: Session, tenant_id: UUID, version_id: UUID, chunk_id: UUID) -> Chunk | None:
    return session.scalar(
        select(Chunk).where(Chunk.tenant_id == tenant_id, Chunk.version_id == version_id, Chunk.id == chunk_id)
    )


def get_chunks_by_point_ids_tenant(session: Session, tenant_id: UUID, point_ids: Iterable[UUID]) -> list[Chunk]:
    ids = list(point_ids)
    if not ids:
        return []
    return list(session.scalars(select(Chunk).where(Chunk.tenant_id == tenant_id, Chunk.point_id.in_(ids))))


def get_chunk_by_id_tenant(session: Session, tenant_id: UUID, chunk_id: UUID) -> Chunk | None:
    return session.scalar(select(Chunk).where(Chunk.tenant_id == tenant_id, Chunk.id == chunk_id))


def get_visual_pages_by_point_ids_tenant(session: Session, tenant_id: UUID, point_ids: Iterable[UUID]) -> list[VisualPage]:
    ids = list(point_ids)
    if not ids:
        return []
    return list(session.scalars(select(VisualPage).where(VisualPage.tenant_id == tenant_id, VisualPage.point_id.in_(ids))))


def list_documents_by_ids(session: Session, tenant_id: UUID, document_ids: Iterable[UUID]) -> list[Document]:
    ids = list(document_ids)
    if not ids:
        return []
    return list(session.scalars(select(Document).where(Document.tenant_id == tenant_id, Document.id.in_(ids))))


def get_version_chunks(session: Session, tenant_id: UUID, version_id: UUID) -> list[Chunk]:
    return list(
        session.scalars(
            select(Chunk)
            .where(Chunk.tenant_id == tenant_id, Chunk.version_id == version_id)
            .order_by(Chunk.modality, Chunk.ordinal)
        )
    )


def get_section_chunks(session: Session, tenant_id: UUID, version_id: UUID, parent_ref: str) -> list[Chunk]:
    return list(
        session.scalars(
            select(Chunk)
            .where(
                Chunk.tenant_id == tenant_id,
                Chunk.version_id == version_id,
                Chunk.parent_ref == parent_ref,
            )
            .order_by(Chunk.ordinal)
        )
    )


def count_chunks(session: Session, tenant_id: UUID, version_id: UUID) -> int:
    from sqlalchemy import func

    return int(
        session.scalar(
            select(func.count()).select_from(Chunk).where(Chunk.tenant_id == tenant_id, Chunk.version_id == version_id)
        )
        or 0
    )


def replace_visual_pages(session: Session, tenant_id: UUID, version_id: UUID, rows: list[dict[str, Any]]) -> None:
    from sqlalchemy import delete

    session.execute(delete(VisualPage).where(VisualPage.tenant_id == tenant_id, VisualPage.version_id == version_id))
    for row in rows:
        session.add(VisualPage(**row))
    session.flush()


def get_visual_pages_by_point_ids(
    session: Session, tenant_id: UUID, version_id: UUID, point_ids: Iterable[UUID]
) -> dict[UUID, VisualPage]:
    ids = list(point_ids)
    if not ids:
        return {}
    rows = session.scalars(
        select(VisualPage).where(
            VisualPage.tenant_id == tenant_id,
            VisualPage.version_id == version_id,
            VisualPage.point_id.in_(ids),
        )
    )
    return {row.point_id: row for row in rows}


def list_visual_pages(session: Session, tenant_id: UUID, version_id: UUID) -> list[VisualPage]:
    return list(
        session.scalars(
            select(VisualPage)
            .where(VisualPage.tenant_id == tenant_id, VisualPage.version_id == version_id)
            .order_by(VisualPage.page_no)
        )
    )


# --- embedding cache ---


def get_embedding_cache(
    session: Session, tenant_id: UUID, modality: str, model_fp: str, input_hash: str
) -> EmbeddingCache | None:
    return session.scalar(
        select(EmbeddingCache).where(
            EmbeddingCache.tenant_id == tenant_id,
            EmbeddingCache.modality == modality,
            EmbeddingCache.model_fp == model_fp,
            EmbeddingCache.input_hash == input_hash,
        )
    )


def create_embedding_cache_if_absent(
    session: Session,
    tenant_id: UUID,
    modality: str,
    model_fp: str,
    input_hash: str,
    object_key: str,
    dimension: int,
    dtype: str,
    checksum: str,
) -> EmbeddingCache:
    stmt = (
        pg_insert(EmbeddingCache)
        .values(
            tenant_id=tenant_id,
            modality=modality,
            model_fp=model_fp,
            input_hash=input_hash,
            object_key=object_key,
            dimension=dimension,
            dtype=dtype,
            checksum=checksum,
        )
        .on_conflict_do_nothing(index_elements=["tenant_id", "modality", "model_fp", "input_hash"])
    )
    session.execute(stmt)
    session.flush()
    row = get_embedding_cache(session, tenant_id, modality, model_fp, input_hash)
    assert row is not None
    return row


def upsert_embedding_cache(
    session: Session,
    tenant_id: UUID,
    modality: str,
    model_fp: str,
    input_hash: str,
    object_key: str,
    dimension: int,
    dtype: str,
    checksum: str,
) -> EmbeddingCache:
    values = {
        "tenant_id": tenant_id,
        "modality": modality,
        "model_fp": model_fp,
        "input_hash": input_hash,
        "object_key": object_key,
        "dimension": dimension,
        "dtype": dtype,
        "checksum": checksum,
    }
    stmt = (
        pg_insert(EmbeddingCache)
        .values(**values)
        .on_conflict_do_update(
            index_elements=["tenant_id", "modality", "model_fp", "input_hash"],
            set_={"object_key": object_key, "dimension": dimension, "dtype": dtype, "checksum": checksum},
        )
    )
    session.execute(stmt)
    session.flush()
    row = get_embedding_cache(session, tenant_id, modality, model_fp, input_hash)
    assert row is not None
    return row


# --- ingestion jobs ---


def create_job(
    session: Session,
    tenant_id: UUID,
    document_id: UUID,
    version_id: UUID,
    idempotency_key: str,
) -> IngestionJob:
    job = IngestionJob(
        id=_new_uuid(),
        tenant_id=tenant_id,
        document_id=document_id,
        version_id=version_id,
        idempotency_key=idempotency_key,
        state=JobState.QUEUED.value,
        stage=JobStage.FINGERPRINT.value,
        progress={},
        attempts=0,
        fencing_token=0,
    )
    session.add(job)
    session.flush()
    return job


def get_job(session: Session, tenant_id: UUID, job_id: UUID, *, for_update: bool = False) -> IngestionJob | None:
    stmt = select(IngestionJob).where(IngestionJob.tenant_id == tenant_id, IngestionJob.id == job_id)
    if for_update:
        stmt = stmt.with_for_update()
    return session.scalar(stmt)


def find_job_by_idempotency(session: Session, tenant_id: UUID, idempotency_key: str) -> IngestionJob | None:
    return session.scalar(
        select(IngestionJob).where(
            IngestionJob.tenant_id == tenant_id, IngestionJob.idempotency_key == idempotency_key
        )
    )


def get_job_for_version(session: Session, tenant_id: UUID, version_id: UUID) -> IngestionJob | None:
    return session.scalar(
        select(IngestionJob)
        .where(IngestionJob.tenant_id == tenant_id, IngestionJob.version_id == version_id)
        .order_by(IngestionJob.created_at.desc())
        .limit(1)
    )


def list_jobs_for_document(session: Session, tenant_id: UUID, document_id: UUID) -> list[IngestionJob]:
    return list(
        session.scalars(
            select(IngestionJob).where(
                IngestionJob.tenant_id == tenant_id, IngestionJob.document_id == document_id
            )
        )
    )


def claim_job(session: Session, job_id: UUID, worker_id: str, lease_seconds: int) -> IngestionJob | None:
    job = session.scalar(select(IngestionJob).where(IngestionJob.id == job_id).with_for_update())
    if job is None:
        return None
    now = utcnow()
    if job.state in (JobState.SUCCEEDED.value, JobState.FAILED.value, JobState.CANCELLED.value):
        session.commit()
        return None
    if job.state == JobState.RUNNING.value:
        if job.lease_expires_at is not None and job.lease_expires_at > now:
            session.commit()
            return None
    job.state = JobState.RUNNING.value
    job.lease_owner = worker_id
    job.lease_expires_at = now + timedelta(seconds=lease_seconds)
    job.fencing_token = int(job.fencing_token or 0) + 1
    job.attempts = int(job.attempts or 0) + 1
    job.started_at = job.started_at or now
    job.last_error_code = None
    session.commit()
    return job


def extend_job_lease(session: Session, job_id: UUID, worker_id: str, fencing_token: int, lease_seconds: int) -> bool:
    result = session.execute(
        update(IngestionJob)
        .where(
            IngestionJob.id == job_id,
            IngestionJob.lease_owner == worker_id,
            IngestionJob.fencing_token == fencing_token,
            IngestionJob.state == JobState.RUNNING.value,
        )
        .values(lease_expires_at=utcnow() + timedelta(seconds=lease_seconds))
    )
    session.commit()
    return getattr(result, "rowcount", 0) > 0


def job_fence_valid(session: Session, job_id: UUID, worker_id: str, fencing_token: int) -> IngestionJob | None:
    job = session.scalar(select(IngestionJob).where(IngestionJob.id == job_id))
    if job is None:
        return None
    if job.state != JobState.RUNNING.value:
        return None
    if job.lease_owner != worker_id or int(job.fencing_token) != int(fencing_token):
        return None
    if job.lease_expires_at is not None and job.lease_expires_at < utcnow():
        return None
    return job


def update_job_progress(
    session: Session, job_id: UUID, fencing_token: int, stage: str, counters: dict[str, Any], *, replace: bool = False
) -> bool:
    job = session.scalar(select(IngestionJob).where(IngestionJob.id == job_id).with_for_update())
    if job is None or int(job.fencing_token) != int(fencing_token) or job.state != JobState.RUNNING.value:
        session.rollback()
        return False
    progress = dict(job.progress or {})
    if replace:
        progress = {}
    stages = dict(progress.get("stages", {}))
    stages[stage] = {**counters, "at": utcnow().isoformat()}
    progress["stages"] = stages
    progress["counters"] = counters
    job.stage = stage
    job.progress = progress
    session.commit()
    return True


# --- outbox ---


def enqueue_outbox(
    session: Session,
    tenant_id: UUID,
    event_type: str,
    aggregate_id: UUID,
    dedup_key: str,
    payload: dict[str, Any],
    *,
    available_at: datetime | None = None,
) -> None:
    stmt = (
        pg_insert(Outbox)
        .values(
            id=_new_uuid(),
            tenant_id=tenant_id,
            event_type=event_type,
            aggregate_id=aggregate_id,
            dedup_key=dedup_key,
            payload=payload,
            available_at=available_at or utcnow(),
            attempts=0,
        )
        .on_conflict_do_nothing(index_elements=["dedup_key"])
    )
    session.execute(stmt)
    session.flush()


def claim_outbox_batch(session: Session, owner: str, limit: int, lease_seconds: int) -> list[Outbox]:
    now = utcnow()
    rows = list(
        session.scalars(
            select(Outbox)
            .where(
                Outbox.published_at.is_(None),
                Outbox.available_at <= now,
                (Outbox.lease_expires_at.is_(None)) | (Outbox.lease_expires_at < now),
            )
            .order_by(Outbox.available_at)
            .limit(limit)
            .with_for_update(skip_locked=True)
        )
    )
    for row in rows:
        row.lease_owner = owner
        row.lease_expires_at = now + timedelta(seconds=lease_seconds)
        row.attempts = int(row.attempts or 0) + 1
    session.commit()
    return rows


def mark_outbox_published(session: Session, outbox_id: UUID, owner: str) -> None:
    session.execute(
        update(Outbox)
        .where(Outbox.id == outbox_id, Outbox.lease_owner == owner, Outbox.published_at.is_(None))
        .values(published_at=utcnow())
    )
    session.commit()


def mark_outbox_error(
    session: Session, outbox_id: UUID, owner: str, error_code: str, retry_after_seconds: float
) -> None:
    session.execute(
        update(Outbox)
        .where(Outbox.id == outbox_id, Outbox.lease_owner == owner)
        .values(
            lease_owner=None,
            lease_expires_at=None,
            last_error_code=error_code,
            available_at=utcnow() + timedelta(seconds=retry_after_seconds),
        )
    )
    session.commit()


# --- query runs / evidence ---


def create_query_run(
    session: Session, tenant_id: UUID, principal_id: UUID, mode: str, question_hash: str, snapshot_id: UUID | None = None
) -> QueryRun:
    run = QueryRun(
        id=_new_uuid(),
        tenant_id=tenant_id,
        principal_id=principal_id,
        mode=mode,
        snapshot_id=snapshot_id,
        status="running",
        question_hash=question_hash,
    )
    session.add(run)
    session.flush()
    return run


def get_query_run(session: Session, tenant_id: UUID, run_id: UUID) -> QueryRun | None:
    return session.scalar(select(QueryRun).where(QueryRun.tenant_id == tenant_id, QueryRun.id == run_id))


def add_query_run_versions(
    session: Session, run_id: UUID, tenant_id: UUID, versions: list[tuple[UUID, UUID]]
) -> None:
    for document_id, version_id in versions:
        stmt = (
            pg_insert(QueryRunVersion)
            .values(run_id=run_id, tenant_id=tenant_id, document_id=document_id, version_id=version_id)
            .on_conflict_do_nothing(index_elements=["run_id", "version_id"])
        )
        session.execute(stmt)
    session.flush()


def list_query_run_versions(session: Session, run_id: UUID) -> list[QueryRunVersion]:
    return list(session.scalars(select(QueryRunVersion).where(QueryRunVersion.run_id == run_id)))


def add_query_evidence(session: Session, run_id: UUID, tenant_id: UUID, evidence: Evidence) -> None:
    stmt = (
        pg_insert(QueryEvidence)
        .values(
            run_id=run_id,
            tenant_id=tenant_id,
            evidence_id=evidence.evidence_id,
            version_id=evidence.version_id,
            source_kind=evidence.kind,
            source_ref=evidence.source_item_refs[0] if evidence.source_item_refs else None,
            citation_json=evidence.model_dump(mode="json"),
        )
        .on_conflict_do_nothing(index_elements=["run_id", "evidence_id"])
    )
    session.execute(stmt)
    session.flush()


def get_query_evidence(session: Session, tenant_id: UUID, run_id: UUID, evidence_id: UUID) -> QueryEvidence | None:
    return session.scalar(
        select(QueryEvidence).where(
            QueryEvidence.tenant_id == tenant_id,
            QueryEvidence.run_id == run_id,
            QueryEvidence.evidence_id == evidence_id,
        )
    )


def complete_query_run(
    session: Session,
    run: QueryRun,
    *,
    status: str,
    selected_path: str | None,
    result: dict[str, Any],
    usage: dict[str, Any],
) -> None:
    run.status = status
    run.selected_path = selected_path
    run.result = result
    run.usage = usage
    run.completed_at = utcnow()
    session.flush()


# --- schema generations / idempotency ---


def ensure_schema_generation(
    session: Session,
    generation_id: str,
    modality: str,
    collection_name: str,
    model_fp: str,
    index_fp: str,
) -> SchemaGeneration:
    existing = session.scalar(
        select(SchemaGeneration).where(
            SchemaGeneration.generation_id == generation_id, SchemaGeneration.modality == modality
        )
    )
    if existing is not None:
        return existing
    row = SchemaGeneration(
        id=_new_uuid(),
        generation_id=generation_id,
        modality=modality,
        collection_name=collection_name,
        model_fp=model_fp,
        index_fp=index_fp,
        status="active",
    )
    session.add(row)
    session.flush()
    return row


def get_idempotency_record(session: Session, tenant_id: UUID, scope: str, key: str) -> IdempotencyRecord | None:
    return session.scalar(
        select(IdempotencyRecord).where(
            IdempotencyRecord.tenant_id == tenant_id,
            IdempotencyRecord.scope == scope,
            IdempotencyRecord.key == key,
        )
    )


def create_idempotency_record_if_absent(
    session: Session,
    tenant_id: UUID,
    scope: str,
    key: str,
    request_digest: str,
    response_locator: dict[str, Any],
) -> IdempotencyRecord:
    stmt = (
        pg_insert(IdempotencyRecord)
        .values(
            tenant_id=tenant_id,
            scope=scope,
            key=key,
            request_digest=request_digest,
            response_locator=response_locator,
        )
        .on_conflict_do_nothing(index_elements=["tenant_id", "scope", "key"])
    )
    session.execute(stmt)
    session.flush()
    row = get_idempotency_record(session, tenant_id, scope, key)
    assert row is not None
    return row
