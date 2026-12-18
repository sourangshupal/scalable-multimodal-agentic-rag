from __future__ import annotations

import asyncio
import base64
import json
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Header, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy.orm import Session

from rag.api.deps import get_auth, get_runtime, get_session
from rag.api.schemas import DocumentDetailOut, DocumentListOut, VersionDetailOut
from rag.domain.errors import NotFoundError, UnavailableError
from rag.domain.models import AuthContext, Permission
from rag.ingestion import service as ingestion_service
from rag.security import grants
from rag.security.upload import stream_upload_to_temp, validate_upload_path
from rag.storage import repositories as repo

router = APIRouter(prefix="/documents", tags=["documents"])


def _document_out(document, active_version_status: str | None = None) -> dict[str, Any]:
    return {
        "document_id": document.id,
        "title": document.title,
        "source_key": document.source_key,
        "mime_type": document.mime_type,
        "lifecycle": document.lifecycle,
        "active_version_id": document.active_version_id,
        "desired_version_id": document.desired_version_id,
        "active_version_status": active_version_status,
        "metadata": dict(document.doc_metadata or {}),
        "created_at": document.created_at.isoformat() if document.created_at else None,
        "updated_at": document.updated_at.isoformat() if document.updated_at else None,
    }


def _version_out(version) -> dict[str, Any]:
    return {
        "version_id": version.id,
        "document_id": version.document_id,
        "version_no": version.version_no,
        "status": version.status,
        "predecessor_version_id": version.predecessor_version_id,
        "expected_text_points": version.expected_text_points,
        "expected_visual_points": version.expected_visual_points,
        "visual_status": version.visual_status,
        "failure_code": version.failure_code,
        "created_at": version.created_at.isoformat() if version.created_at else None,
        "indexed_at": version.indexed_at.isoformat() if version.indexed_at else None,
        "activated_at": version.activated_at.isoformat() if version.activated_at else None,
        "superseded_at": version.superseded_at.isoformat() if version.superseded_at else None,
    }


async def _handle_file_upload(
    *,
    runtime,
    auth: AuthContext,
    upload: UploadFile,
    title: str,
    source_key: str | None,
    idempotency_key: str | None,
    document_id: UUID | None,
    expected_active_version_id: UUID | None,
) -> JSONResponse:
    settings = runtime.settings
    tmp_path = await stream_upload_to_temp(upload, settings)
    try:
        valid = await asyncio.to_thread(
            validate_upload_path, tmp_path, upload.filename or "", upload.content_type, settings
        )

        def _admit() -> ingestion_service.UploadAdmission:
            with runtime.session_factory() as session:
                return ingestion_service.admit_upload(
                    session,
                    settings,
                    runtime.store,
                    auth,
                    valid,
                    title=title,
                    source_key=source_key,
                    idempotency_key=idempotency_key,
                    document_id=document_id,
                    expected_active_version_id=expected_active_version_id,
                )

        admission = await asyncio.to_thread(_admit)
    finally:
        tmp_path.unlink(missing_ok=True)
    return JSONResponse(status_code=admission.status_code, content=admission.body)


@router.post("")
async def upload_document(
    file: UploadFile = File(...),
    title: str = Form(default=""),
    source_key: str | None = Form(default=None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    auth: AuthContext = Depends(get_auth),
    runtime=Depends(get_runtime),
) -> JSONResponse:
    return await _handle_file_upload(
        runtime=runtime,
        auth=auth,
        upload=file,
        title=title.strip() or (source_key or "Untitled document"),
        source_key=source_key,
        idempotency_key=idempotency_key,
        document_id=None,
        expected_active_version_id=None,
    )


@router.post("/{document_id}/versions")
async def upload_document_version(
    document_id: UUID,
    file: UploadFile = File(...),
    expected_active_version_id: UUID | None = Form(default=None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    auth: AuthContext = Depends(get_auth),
    runtime=Depends(get_runtime),
) -> JSONResponse:
    return await _handle_file_upload(
        runtime=runtime,
        auth=auth,
        upload=file,
        title="",
        source_key=None,
        idempotency_key=idempotency_key,
        document_id=document_id,
        expected_active_version_id=expected_active_version_id,
    )


@router.get("", response_model=DocumentListOut)
def list_documents(
    limit: int = 50,
    cursor: str | None = None,
    auth: AuthContext = Depends(get_auth),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    limit = max(1, min(limit, 100))
    authorized = set(grants.authorized_document_ids(session, auth))
    documents = repo.list_documents(session, auth.tenant_id, document_ids=authorized, lifecycle="active")
    documents.sort(key=lambda d: (d.created_at, str(d.id)))

    if cursor:
        try:
            decoded = json.loads(base64.urlsafe_b64decode(cursor.encode("ascii")).decode("utf-8"))
            cursor_key = (decoded["created_at"], decoded["id"])
        except Exception:
            cursor_key = None
    else:
        cursor_key = None
    if cursor_key is not None:
        documents = [d for d in documents if (d.created_at.isoformat(), str(d.id)) > cursor_key]

    page = documents[:limit]
    next_cursor = None
    if len(documents) > limit:
        last = page[-1]
        next_cursor = base64.urlsafe_b64encode(
            json.dumps({"created_at": last.created_at.isoformat(), "id": str(last.id)}).encode("utf-8")
        ).decode("ascii")

    version_status: dict[UUID, str] = {}
    for document in page:
        if document.active_version_id:
            version = repo.get_version(session, auth.tenant_id, document.active_version_id)
            if version is not None:
                version_status[version.id] = version.status
    return {"items": [_document_out(d, version_status.get(d.active_version_id) if d.active_version_id else None) for d in page], "next_cursor": next_cursor}


@router.get("/{document_id}", response_model=DocumentDetailOut)
def get_document(
    document_id: UUID,
    auth: AuthContext = Depends(get_auth),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    document = grants.authorize_document(session, auth, document_id, Permission.READ)
    if document is None:
        raise NotFoundError("Document not found")
    versions = repo.list_versions(session, auth.tenant_id, document.id)
    active_status = next((v.status for v in versions if v.id == document.active_version_id), None)
    return {
        "document": _document_out(document, active_status),
        "versions": [_version_out(v) for v in versions],
    }


@router.get("/{document_id}/versions/{version_id}", response_model=VersionDetailOut)
def get_version(
    document_id: UUID,
    version_id: UUID,
    auth: AuthContext = Depends(get_auth),
    session: Session = Depends(get_session),
    runtime=Depends(get_runtime),
) -> dict[str, Any]:
    document = grants.authorize_document(session, auth, document_id, Permission.READ)
    if document is None:
        raise NotFoundError("Document not found")
    version = repo.get_version(session, auth.tenant_id, version_id)
    if version is None or version.document_id != document_id:
        raise NotFoundError("Version not found")
    manifest = None
    if version.manifest_key:
        try:
            raw = runtime.store.get_bytes(version.manifest_key)
            manifest_obj = json.loads(raw.decode("utf-8"))
            manifest = {
                "expected_text_points": manifest_obj.get("expected_text_points"),
                "expected_visual_points": manifest_obj.get("expected_visual_points"),
                "visual_status": manifest_obj.get("visual_status"),
                "diff": manifest_obj.get("diff"),
                "counters": manifest_obj.get("counters"),
                "warnings": manifest_obj.get("warnings"),
            }
        except Exception as exc:  # noqa: BLE001
            raise UnavailableError(f"Manifest unavailable: {type(exc).__name__}") from exc
    return {"version": _version_out(version), "manifest": manifest}


@router.get("/{document_id}/versions/{version_id}/diff")
def get_version_diff(
    document_id: UUID,
    version_id: UUID,
    against: UUID,
    auth: AuthContext = Depends(get_auth),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    return ingestion_service.version_diff(session, auth, document_id, version_id, against)


@router.get("/{document_id}/versions/{version_id}/duplicates")
def get_version_duplicates(
    document_id: UUID,
    version_id: UUID,
    auth: AuthContext = Depends(get_auth),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    candidates = ingestion_service.list_duplicate_candidates(session, auth, document_id, version_id)
    return {"version_id": str(version_id), "candidates": candidates}


@router.get("/{document_id}/jobs")
def list_document_jobs(
    document_id: UUID,
    auth: AuthContext = Depends(get_auth),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    document = grants.authorize_document(session, auth, document_id, Permission.READ)
    if document is None:
        raise NotFoundError("Document not found")
    jobs = repo.list_jobs_for_document(session, auth.tenant_id, document_id)
    return {
        "jobs": [
            {
                "job_id": str(job.id),
                "version_id": str(job.version_id),
                "state": job.state,
                "stage": job.stage,
                "attempts": job.attempts,
                "error_code": job.last_error_code,
                "created_at": job.created_at.isoformat() if job.created_at else None,
                "finished_at": job.finished_at.isoformat() if job.finished_at else None,
            }
            for job in jobs
        ]
    }


@router.get("/{document_id}/versions/{version_id}/chunks")
def list_version_chunks(
    document_id: UUID,
    version_id: UUID,
    auth: AuthContext = Depends(get_auth),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    document = grants.authorize_document(session, auth, document_id, Permission.READ)
    if document is None:
        raise NotFoundError("Document not found")
    version = repo.get_version(session, auth.tenant_id, version_id)
    if version is None or version.document_id != document_id:
        raise NotFoundError("Version not found")
    chunks = repo.get_version_chunks(session, auth.tenant_id, version_id)
    return {
        "version_id": str(version_id),
        "chunks": [
            {
                "chunk_id": str(chunk.id),
                "ordinal": chunk.ordinal,
                "modality": chunk.modality,
                "section_path": chunk.section_path,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "text": chunk.text,
                "content_hash": chunk.content_hash,
                "artifact_key": chunk.artifact_key,
                "provenance": chunk.provenance,
            }
            for chunk in chunks
        ],
    }


@router.get("/{document_id}/versions/{version_id}/chunks/{chunk_id}/artifact")
def get_chunk_artifact(
    document_id: UUID,
    version_id: UUID,
    chunk_id: UUID,
    auth: AuthContext = Depends(get_auth),
    session: Session = Depends(get_session),
    runtime=Depends(get_runtime),
) -> StreamingResponse:
    document = grants.authorize_document(session, auth, document_id, Permission.READ)
    if document is None:
        raise NotFoundError("Document not found")
    version = repo.get_version(session, auth.tenant_id, version_id)
    if version is None or version.document_id != document_id:
        raise NotFoundError("Version not found")
    chunk = repo.get_chunk_by_id(session, auth.tenant_id, version_id, chunk_id)
    if chunk is None or not chunk.artifact_key:
        raise NotFoundError("Chunk artifact not found")
    key = str(chunk.artifact_key)
    if not key.startswith(f"tenants/{auth.tenant_id}/"):
        raise NotFoundError("Chunk artifact not found")
    try:
        exists = runtime.store.exists(key)
    except Exception as exc:  # noqa: BLE001
        raise UnavailableError(f"Object store unavailable: {type(exc).__name__}") from exc
    if not exists:
        raise NotFoundError("Chunk artifact not found")
    media_type = "image/png" if key.endswith(".png") else "application/json"
    return StreamingResponse(runtime.store.iter_bytes(key), media_type=media_type)


@router.get("/{document_id}/versions/{version_id}/pages/{page_no}/image")
def get_version_page_image(
    document_id: UUID,
    version_id: UUID,
    page_no: int,
    auth: AuthContext = Depends(get_auth),
    session: Session = Depends(get_session),
    runtime=Depends(get_runtime),
) -> StreamingResponse:
    document = grants.authorize_document(session, auth, document_id, Permission.READ)
    if document is None:
        raise NotFoundError("Document not found")
    version = repo.get_version(session, auth.tenant_id, version_id)
    if version is None or version.document_id != document_id:
        raise NotFoundError("Version not found")
    if not version.parsed_artifact_key:
        raise NotFoundError("Page image not available")
    try:
        manifest = json.loads(runtime.store.get_bytes(version.parsed_artifact_key).decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise UnavailableError(f"Parse manifest unavailable: {type(exc).__name__}") from exc
    page = next((p for p in manifest.get("pages", []) if int(p.get("page_no", 0)) == page_no), None)
    if page is None or not page.get("key"):
        raise NotFoundError("Page image not available")
    try:
        exists = runtime.store.exists(str(page["key"]))
    except Exception as exc:  # noqa: BLE001
        raise UnavailableError(f"Object store unavailable: {type(exc).__name__}") from exc
    if not exists:
        raise NotFoundError("Page image not available")
    return StreamingResponse(runtime.store.iter_bytes(str(page["key"])), media_type="image/png")


@router.delete("/{document_id}")
def delete_document(
    document_id: UUID,
    auth: AuthContext = Depends(get_auth),
    session: Session = Depends(get_session),
) -> JSONResponse:
    result = ingestion_service.delete_document(session, auth, document_id)
    return JSONResponse(status_code=202, content=result)
