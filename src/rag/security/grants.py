from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from rag.domain.models import AuthContext, Permission, VersionStatus
from rag.storage.tables import Document, DocumentGrant, DocumentVersion


@dataclass(frozen=True)
class VersionRef:
    document_id: UUID
    version_id: UUID
    document_title: str
    version_no: int
    source_key: str
    mime_type: str
    source_uri: str | None = None
    doc_metadata: dict | None = None


def _readable_join(stmt, tenant_id: UUID, principal_id: UUID):
    return stmt.join(
        DocumentGrant,
        (DocumentGrant.document_id == Document.id)
        & (DocumentGrant.tenant_id == Document.tenant_id)
        & (DocumentGrant.principal_id == principal_id)
        & (DocumentGrant.permission == Permission.READ.value),
    ).where(Document.tenant_id == tenant_id, Document.lifecycle == "active")


def authorized_document_ids(
    session: Session,
    auth: AuthContext,
    document_ids: Iterable[UUID] | None = None,
    *,
    permission: Permission = Permission.READ,
) -> list[UUID]:
    stmt = (
        select(Document.id)
        .join(
            DocumentGrant,
            (DocumentGrant.document_id == Document.id)
            & (DocumentGrant.tenant_id == Document.tenant_id)
            & (DocumentGrant.principal_id == auth.principal_id)
            & (DocumentGrant.permission == permission.value),
        )
        .where(Document.tenant_id == auth.tenant_id, Document.lifecycle == "active")
    )
    if document_ids is not None:
        ids = list(document_ids)
        if not ids:
            return []
        stmt = stmt.where(Document.id.in_(ids))
    return list(session.scalars(stmt))


def has_permission(session: Session, auth: AuthContext, document_id: UUID, permission: Permission) -> bool:
    row = session.scalar(
        select(DocumentGrant.id).where(
            DocumentGrant.tenant_id == auth.tenant_id,
            DocumentGrant.document_id == document_id,
            DocumentGrant.principal_id == auth.principal_id,
            DocumentGrant.permission == permission.value,
        )
    )
    return row is not None


def authorized_active_versions(
    session: Session,
    auth: AuthContext,
    document_ids: Iterable[UUID] | None = None,
) -> list[VersionRef]:
    stmt = _readable_join(
        select(Document, DocumentVersion)
        .join(DocumentVersion, DocumentVersion.id == Document.active_version_id)
        .where(DocumentVersion.status.in_([VersionStatus.READY.value])),
        auth.tenant_id,
        auth.principal_id,
    )
    if document_ids is not None:
        ids = list(document_ids)
        if not ids:
            return []
        stmt = stmt.where(Document.id.in_(ids))
    refs: list[VersionRef] = []
    for document, version in session.execute(stmt).all():
        refs.append(
            VersionRef(
                document_id=document.id,
                version_id=version.id,
                document_title=document.title,
                version_no=version.version_no,
                source_key=document.source_key,
                mime_type=document.mime_type,
                source_uri=(document.doc_metadata or {}).get("source_uri"),
                doc_metadata=dict(document.doc_metadata or {}),
            )
        )
    return refs


def authorized_historical_versions(
    session: Session, auth: AuthContext, version_ids: Iterable[UUID]
) -> list[VersionRef]:
    ids = list(version_ids)
    if not ids:
        return []
    stmt = _readable_join(
        select(Document, DocumentVersion)
        .join(DocumentVersion, DocumentVersion.document_id == Document.id)
        .where(
            DocumentVersion.id.in_(ids),
            DocumentVersion.status.in_([VersionStatus.READY.value, VersionStatus.SUPERSEDED.value]),
        ),
        auth.tenant_id,
        auth.principal_id,
    )
    refs: list[VersionRef] = []
    for document, version in session.execute(stmt).all():
        refs.append(
            VersionRef(
                document_id=document.id,
                version_id=version.id,
                document_title=document.title,
                version_no=version.version_no,
                source_key=document.source_key,
                mime_type=document.mime_type,
                source_uri=(document.doc_metadata or {}).get("source_uri"),
                doc_metadata=dict(document.doc_metadata or {}),
            )
        )
    return refs


def authorize_version_ids(session: Session, auth: AuthContext, version_ids: Iterable[UUID]) -> set[UUID]:
    """Recheck current grant + non-deleted status for evidence about to leave the retrieval layer."""
    ids = list(set(version_ids))
    if not ids:
        return set()
    rows = session.scalars(
        select(DocumentVersion.id)
        .join(Document, (Document.id == DocumentVersion.document_id) & (Document.tenant_id == DocumentVersion.tenant_id))
        .join(
            DocumentGrant,
            (DocumentGrant.document_id == Document.id)
            & (DocumentGrant.tenant_id == Document.tenant_id)
            & (DocumentGrant.principal_id == auth.principal_id)
            & (DocumentGrant.permission == Permission.READ.value),
        )
        .where(
            DocumentVersion.tenant_id == auth.tenant_id,
            DocumentVersion.id.in_(ids),
            Document.lifecycle == "active",
        )
    )
    return set(rows)


def authorize_document(session: Session, auth: AuthContext, document_id: UUID, permission: Permission = Permission.READ) -> Document | None:
    return session.scalar(
        select(Document)
        .join(
            DocumentGrant,
            (DocumentGrant.document_id == Document.id)
            & (DocumentGrant.tenant_id == Document.tenant_id)
            & (DocumentGrant.principal_id == auth.principal_id)
            & (DocumentGrant.permission == permission.value),
        )
        .where(Document.tenant_id == auth.tenant_id, Document.id == document_id, Document.lifecycle == "active")
    )
