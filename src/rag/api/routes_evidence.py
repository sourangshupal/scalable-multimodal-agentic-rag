from __future__ import annotations

import mimetypes
from uuid import UUID

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from rag.api.deps import get_auth, get_runtime, get_session
from rag.domain.errors import NotFoundError, UnavailableError
from rag.domain.models import AuthContext
from rag.security import grants
from rag.storage import repositories as repo

router = APIRouter(prefix="/evidence", tags=["evidence"])


def _load_evidence(session: Session, auth: AuthContext, runtime, run_id: UUID, evidence_id: UUID):
    run = repo.get_query_run(session, auth.tenant_id, run_id)
    if run is None or run.principal_id != auth.principal_id:
        raise NotFoundError("Evidence not found")
    row = repo.get_query_evidence(session, auth.tenant_id, run_id, evidence_id)
    if row is None:
        raise NotFoundError("Evidence not found")
    authorized = grants.authorize_version_ids(session, auth, [row.version_id])
    if row.version_id not in authorized:
        raise NotFoundError("Evidence not found")
    return run, row, dict(row.citation_json or {})


@router.get("/{run_id}/{evidence_id}")
def get_evidence(
    run_id: UUID,
    evidence_id: UUID,
    auth: AuthContext = Depends(get_auth),
    session: Session = Depends(get_session),
    runtime=Depends(get_runtime),
) -> dict:
    run, row, citation = _load_evidence(session, auth, runtime, run_id, evidence_id)
    return {
        "run_id": str(run_id),
        "evidence_id": str(evidence_id),
        "kind": citation.get("kind") or row.source_kind,
        "document_id": citation.get("document_id"),
        "version_id": str(row.version_id),
        "title": citation.get("title"),
        "page_numbers": citation.get("page_numbers", []),
        "section_path": citation.get("section_path", []),
        "source_item_refs": citation.get("source_item_refs", []),
        "bbox": citation.get("bbox", []),
        "text": citation.get("text"),
        "artifact_id": citation.get("artifact_id"),
        "retrieval_tool": citation.get("retrieval_tool"),
        "rank": citation.get("rank"),
        "score": citation.get("score"),
        "source_uri": citation.get("source_uri"),
        "citation": citation,
        "artifact_url": (
            f"/api/v1/evidence/{run_id}/{evidence_id}/artifact" if citation.get("artifact_id") else None
        ),
    }


@router.get("/{run_id}/{evidence_id}/artifact")
def get_evidence_artifact(
    run_id: UUID,
    evidence_id: UUID,
    auth: AuthContext = Depends(get_auth),
    session: Session = Depends(get_session),
    runtime=Depends(get_runtime),
) -> StreamingResponse:
    run, row, citation = _load_evidence(session, auth, runtime, run_id, evidence_id)
    artifact_key = citation.get("artifact_id")
    if not artifact_key:
        raise NotFoundError("Evidence has no stored artifact")
    tenant_prefix = f"tenants/{auth.tenant_id}/"
    if not str(artifact_key).startswith(tenant_prefix):
        raise NotFoundError("Evidence has no stored artifact")
    try:
        exists = runtime.store.exists(str(artifact_key))
    except Exception as exc:  # noqa: BLE001
        raise UnavailableError(f"Object store unavailable: {type(exc).__name__}") from exc
    if not exists:
        raise NotFoundError("Artifact not found")
    media_type = "image/png" if str(artifact_key).endswith(".png") else (
        "application/json" if str(artifact_key).endswith(".json") else (mimetypes.guess_type(str(artifact_key))[0] or "application/octet-stream")
    )
    return StreamingResponse(runtime.store.iter_bytes(str(artifact_key)), media_type=media_type)
