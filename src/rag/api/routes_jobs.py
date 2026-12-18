from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from rag.api.deps import get_auth, get_runtime, get_session
from rag.domain.errors import NotFoundError
from rag.domain.models import AuthContext, Permission
from rag.ingestion import service as ingestion_service
from rag.security import grants
from rag.storage import repositories as repo

router = APIRouter(prefix="/jobs", tags=["jobs"])


def _job_out(job, *, retryable: bool) -> dict:
    progress = job.progress or {}
    return {
        "job_id": job.id,
        "document_id": job.document_id,
        "version_id": job.version_id,
        "state": job.state,
        "stage": job.stage,
        "attempts": job.attempts,
        "progress": progress,
        "counters": progress.get("counters", {}),
        "metrics": job.metrics,
        "error_code": job.last_error_code,
        "retryable": retryable,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "finished_at": job.finished_at.isoformat() if job.finished_at else None,
    }


@router.get("/{job_id}")
def get_job(
    job_id: UUID,
    auth: AuthContext = Depends(get_auth),
    session: Session = Depends(get_session),
    runtime=Depends(get_runtime),
) -> dict:
    job = repo.get_job(session, auth.tenant_id, job_id)
    if job is None:
        raise NotFoundError("Job not found")
    if not grants.has_permission(session, auth, job.document_id, Permission.READ):
        raise NotFoundError("Job not found")
    retryable = job.state in ("FAILED", "RETRYING") and int(job.attempts or 0) < runtime.settings.celery_retry_max + 1
    return _job_out(job, retryable=retryable)


@router.post("/{job_id}/retry")
def retry_job(
    job_id: UUID,
    auth: AuthContext = Depends(get_auth),
    session: Session = Depends(get_session),
) -> JSONResponse:
    result = ingestion_service.retry_job(session, auth, job_id)
    return JSONResponse(status_code=202, content=result)


@router.post("/{job_id}/cancel")
def cancel_job(
    job_id: UUID,
    auth: AuthContext = Depends(get_auth),
    session: Session = Depends(get_session),
) -> JSONResponse:
    result = ingestion_service.cancel_job(session, auth, job_id)
    return JSONResponse(status_code=202, content=result)
