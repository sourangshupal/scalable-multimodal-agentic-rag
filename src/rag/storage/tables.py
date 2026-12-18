from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


def _pk() -> Mapped[uuid.UUID]:
    return mapped_column(Uuid, primary_key=True, default=uuid.uuid4)


def _created_at() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())


class Tenant(Base):
    __tablename__ = "tenants"

    id: Mapped[uuid.UUID] = _pk()
    name: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = _created_at()


class Principal(Base):
    __tablename__ = "principals"
    __table_args__ = (
        UniqueConstraint("tenant_id", "subject", name="uq_principals_tenant_subject"),
        UniqueConstraint("id", "tenant_id", name="uq_principals_id_tenant"),
    )

    id: Mapped[uuid.UUID] = _pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("tenants.id", ondelete="RESTRICT"), nullable=False)
    subject: Mapped[str] = mapped_column(Text, nullable=False)
    role: Mapped[str] = mapped_column(Text, nullable=False, default="member")
    created_at: Mapped[datetime] = _created_at()


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("tenant_id", "source_key", name="uq_documents_tenant_source_key"),
        UniqueConstraint("id", "tenant_id", name="uq_documents_id_tenant"),
        Index("ix_documents_tenant_lifecycle", "tenant_id", "lifecycle"),
    )

    id: Mapped[uuid.UUID] = _pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("tenants.id", ondelete="RESTRICT"), nullable=False)
    source_key: Mapped[str] = mapped_column(Text, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    mime_type: Mapped[str] = mapped_column(Text, nullable=False)
    active_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("document_versions.id", use_alter=True, name="fk_documents_active_version"), nullable=True
    )
    desired_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("document_versions.id", use_alter=True, name="fk_documents_desired_version"), nullable=True
    )
    next_version: Mapped[int] = mapped_column(Integer, nullable=False, default=1, server_default=text("1"))
    lifecycle: Mapped[str] = mapped_column(Text, nullable=False, default="active", server_default=text("'active'"))
    doc_metadata: Mapped[dict[str, Any]] = mapped_column("metadata", JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    created_at: Mapped[datetime] = _created_at()
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class DocumentGrant(Base):
    __tablename__ = "document_grants"
    __table_args__ = (
        CheckConstraint("principal_id IS NOT NULL OR group_id IS NOT NULL", name="ck_document_grants_subject"),
        UniqueConstraint("document_id", "principal_id", "permission", name="uq_document_grants_principal"),
        UniqueConstraint("document_id", "group_id", "permission", name="uq_document_grants_group"),
        Index("ix_document_grants_principal_document", "principal_id", "document_id"),
        ForeignKeyConstraint(
            ["document_id", "tenant_id"], ["documents.id", "documents.tenant_id"], name="fk_document_grants_document", ondelete="RESTRICT"
        ),
    )

    id: Mapped[uuid.UUID] = _pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("tenants.id", ondelete="RESTRICT"), nullable=False)
    document_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    principal_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True)
    group_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True)
    permission: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = _created_at()


class Blob(Base):
    __tablename__ = "blobs"
    __table_args__ = (
        UniqueConstraint("tenant_id", "sha256", name="uq_blobs_tenant_sha256"),
        UniqueConstraint("id", "tenant_id", name="uq_blobs_id_tenant"),
    )

    id: Mapped[uuid.UUID] = _pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("tenants.id", ondelete="RESTRICT"), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    byte_size: Mapped[int] = mapped_column(BigInteger, nullable=False)
    object_key: Mapped[str] = mapped_column(Text, nullable=False)
    state: Mapped[str] = mapped_column(Text, nullable=False, default="ready")
    mime_type: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = _created_at()


class DocumentVersion(Base):
    __tablename__ = "document_versions"
    __table_args__ = (
        UniqueConstraint("document_id", "version_no", name="uq_document_versions_doc_version_no"),
        UniqueConstraint("id", "tenant_id", name="uq_document_versions_id_tenant"),
        ForeignKeyConstraint(
            ["document_id", "tenant_id"], ["documents.id", "documents.tenant_id"], name="fk_document_versions_document", ondelete="RESTRICT"
        ),
        ForeignKeyConstraint(
            ["blob_id", "tenant_id"], ["blobs.id", "blobs.tenant_id"], name="fk_document_versions_blob", ondelete="RESTRICT"
        ),
        Index("ix_document_versions_document_status", "document_id", "status"),
    )

    id: Mapped[uuid.UUID] = _pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    document_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    version_no: Mapped[int] = mapped_column(Integer, nullable=False)
    blob_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    parser_fp: Mapped[str] = mapped_column(String(64), nullable=False)
    chunker_fp: Mapped[str] = mapped_column(String(64), nullable=False)
    index_fp: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="RECEIVED")
    predecessor_version_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("document_versions.id"), nullable=True)
    manifest_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    parsed_artifact_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    expected_text_points: Mapped[int | None] = mapped_column(Integer, nullable=True)
    expected_visual_points: Mapped[int | None] = mapped_column(Integer, nullable=True)
    visual_status: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = _created_at()
    indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    activated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    superseded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    failure_code: Mapped[str | None] = mapped_column(Text, nullable=True)


class ParseArtifact(Base):
    __tablename__ = "parse_artifacts"
    __table_args__ = (
        UniqueConstraint("tenant_id", "blob_id", "parser_fp", name="uq_parse_artifacts_blob_parser"),
        ForeignKeyConstraint(
            ["blob_id", "tenant_id"], ["blobs.id", "blobs.tenant_id"], name="fk_parse_artifacts_blob", ondelete="RESTRICT"
        ),
    )

    id: Mapped[uuid.UUID] = _pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    blob_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    parser_fp: Mapped[str] = mapped_column(String(64), nullable=False)
    docling_json_key: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_text_key: Mapped[str] = mapped_column(Text, nullable=False)
    manifest_key: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="ready")
    created_at: Mapped[datetime] = _created_at()


class MinhashSignature(Base):
    __tablename__ = "minhash_signatures"
    __table_args__ = (
        ForeignKeyConstraint(
            ["version_id", "tenant_id"], ["document_versions.id", "document_versions.tenant_id"], name="fk_minhash_version", ondelete="RESTRICT"
        ),
    )

    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    version_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    scheme_fp: Mapped[str] = mapped_column(String(64), primary_key=True)
    signature: Mapped[bytes] = mapped_column(nullable=False)
    shingle_count: Mapped[int] = mapped_column(Integer, nullable=False)
    normalized_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = _created_at()


class DuplicateCandidate(Base):
    __tablename__ = "duplicate_candidates"
    __table_args__ = (
        ForeignKeyConstraint(
            ["version_id", "tenant_id"], ["document_versions.id", "document_versions.tenant_id"], name="fk_dup_cand_version", ondelete="RESTRICT"
        ),
        ForeignKeyConstraint(
            ["candidate_version_id", "tenant_id"],
            ["document_versions.id", "document_versions.tenant_id"],
            name="fk_dup_cand_candidate",
            ondelete="RESTRICT",
        ),
    )

    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    version_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    candidate_version_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    scheme_fp: Mapped[str] = mapped_column(String(64), primary_key=True)
    estimated_jaccard: Mapped[float] = mapped_column(Float, nullable=False)
    confirmed_jaccard: Mapped[float | None] = mapped_column(Float, nullable=True)
    review_status: Mapped[str] = mapped_column(Text, nullable=False, default="pending")


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("version_id", "ordinal", "modality", name="uq_chunks_version_ordinal_modality"),
        UniqueConstraint("point_id", name="uq_chunks_point_id"),
        UniqueConstraint("id", "tenant_id", name="uq_chunks_id_tenant"),
        ForeignKeyConstraint(
            ["version_id", "tenant_id"], ["document_versions.id", "document_versions.tenant_id"], name="fk_chunks_version", ondelete="RESTRICT"
        ),
        Index("ix_chunks_version_ordinal", "version_id", "ordinal"),
    )

    id: Mapped[uuid.UUID] = _pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    document_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    version_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    modality: Mapped[str] = mapped_column(Text, nullable=False)
    section_path: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    page_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    embedding_input_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    provenance: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    parent_ref: Mapped[str | None] = mapped_column(Text, nullable=True)
    artifact_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    point_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)


class VisualPage(Base):
    __tablename__ = "visual_pages"
    __table_args__ = (
        UniqueConstraint("version_id", "page_no", "model_fp", name="uq_visual_pages_version_page_model"),
        UniqueConstraint("point_id", name="uq_visual_pages_point_id"),
        ForeignKeyConstraint(
            ["version_id", "tenant_id"], ["document_versions.id", "document_versions.tenant_id"], name="fk_visual_pages_version", ondelete="RESTRICT"
        ),
    )

    id: Mapped[uuid.UUID] = _pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    document_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    version_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    page_no: Mapped[int] = mapped_column(Integer, nullable=False)
    image_key: Mapped[str] = mapped_column(Text, nullable=False)
    image_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    dimensions: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    point_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    model_fp: Mapped[str] = mapped_column(String(64), nullable=False)


class EmbeddingCache(Base):
    __tablename__ = "embedding_cache"
    __table_args__ = (UniqueConstraint("tenant_id", "modality", "model_fp", "input_hash", name="uq_embedding_cache_key"),)

    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    modality: Mapped[str] = mapped_column(Text, primary_key=True)
    model_fp: Mapped[str] = mapped_column(String(64), primary_key=True)
    input_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    object_key: Mapped[str] = mapped_column(Text, nullable=False)
    dimension: Mapped[int] = mapped_column(Integer, nullable=False)
    dtype: Mapped[str] = mapped_column(Text, nullable=False)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = _created_at()


class IngestionJob(Base):
    __tablename__ = "ingestion_jobs"
    __table_args__ = (
        UniqueConstraint("tenant_id", "idempotency_key", name="uq_ingestion_jobs_idempotency"),
        Index("ix_ingestion_jobs_state_lease", "state", "lease_expires_at"),
    )

    id: Mapped[uuid.UUID] = _pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("tenants.id", ondelete="RESTRICT"), nullable=False)
    document_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    version_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    idempotency_key: Mapped[str] = mapped_column(Text, nullable=False)
    state: Mapped[str] = mapped_column(Text, nullable=False, default="QUEUED")
    stage: Mapped[str | None] = mapped_column(Text, nullable=True)
    progress: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    lease_owner: Mapped[str | None] = mapped_column(Text, nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    fencing_token: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default=text("0"))
    last_error_code: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = _created_at()
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    metrics: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)


class Outbox(Base):
    __tablename__ = "outbox"
    __table_args__ = (
        UniqueConstraint("dedup_key", name="uq_outbox_dedup_key"),
        Index("ix_outbox_pending", "available_at", postgresql_where=text("published_at IS NULL")),
    )

    id: Mapped[uuid.UUID] = _pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    event_type: Mapped[str] = mapped_column(Text, nullable=False)
    aggregate_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    dedup_key: Mapped[str] = mapped_column(Text, nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    lease_owner: Mapped[str | None] = mapped_column(Text, nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error_code: Mapped[str | None] = mapped_column(Text, nullable=True)


class QueryRun(Base):
    __tablename__ = "query_runs"
    __table_args__ = (Index("ix_query_runs_tenant_principal", "tenant_id", "principal_id"),)

    id: Mapped[uuid.UUID] = _pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("tenants.id", ondelete="RESTRICT"), nullable=False)
    principal_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    mode: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="queued")
    selected_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    trace_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    question_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    usage: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = _created_at()
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class QueryRunVersion(Base):
    __tablename__ = "query_run_versions"
    __table_args__ = (
        ForeignKeyConstraint(
            ["version_id", "tenant_id"], ["document_versions.id", "document_versions.tenant_id"], name="fk_qrv_version", ondelete="RESTRICT"
        ),
    )

    run_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("query_runs.id", ondelete="CASCADE"), primary_key=True)
    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    document_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    version_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)


class QueryEvidence(Base):
    __tablename__ = "query_evidence"
    __table_args__ = (
        ForeignKeyConstraint(
            ["version_id", "tenant_id"], ["document_versions.id", "document_versions.tenant_id"], name="fk_query_evidence_version", ondelete="RESTRICT"
        ),
    )

    run_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("query_runs.id", ondelete="CASCADE"), primary_key=True)
    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    evidence_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    version_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    source_kind: Mapped[str] = mapped_column(Text, nullable=False)
    source_ref: Mapped[str | None] = mapped_column(Text, nullable=True)
    citation_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = _created_at()


class SchemaGeneration(Base):
    __tablename__ = "schema_generations"
    __table_args__ = (UniqueConstraint("generation_id", "modality", name="uq_schema_generations_gen_modality"),)

    id: Mapped[uuid.UUID] = _pk()
    generation_id: Mapped[str] = mapped_column(Text, nullable=False)
    modality: Mapped[str] = mapped_column(Text, nullable=False)
    collection_name: Mapped[str] = mapped_column(Text, nullable=False)
    model_fp: Mapped[str] = mapped_column(String(64), nullable=False)
    index_fp: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="active")
    created_at: Mapped[datetime] = _created_at()


class IdempotencyRecord(Base):
    __tablename__ = "idempotency_records"

    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    scope: Mapped[str] = mapped_column(Text, primary_key=True)
    key: Mapped[str] = mapped_column(Text, primary_key=True)
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    response_locator: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = _created_at()
