from __future__ import annotations

import os
from uuid import UUID

import structlog

from rag.config import get_settings
from rag.ingestion.indexer import run_ingestion_job
from rag.runtime import Runtime, build_runtime
from rag.workers.celery_app import celery_app

logger = structlog.get_logger(__name__)

_runtime: Runtime | None = None


def _get_runtime() -> Runtime:
    global _runtime
    if _runtime is None:
        _runtime = build_runtime(get_settings())
    return _runtime


@celery_app.task(name="rag.ingest_version", bind=True, max_retries=0)
def ingest_version(self, job_id: str) -> str:
    worker_id = f"celery-{os.getpid()}-{UUID(job_id).hex[:8]}"
    logger.info("ingestion_task_started", job_id=job_id)
    try:
        runtime = _get_runtime()
        outcome = run_ingestion_job(UUID(job_id), runtime, worker_id=worker_id)
        logger.info("ingestion_task_finished", job_id=job_id, outcome=outcome)
        return outcome
    except Exception:
        logger.exception("ingestion_task_crashed", job_id=job_id)
        raise
