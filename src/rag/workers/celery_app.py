from __future__ import annotations

from celery import Celery

from rag.config import Settings, get_settings


def create_celery_app(settings: Settings | None = None) -> Celery:
    settings = settings or get_settings()
    app = Celery("rag", broker=settings.redis_broker_url, include=["rag.workers.tasks"])
    app.conf.update(
        task_default_queue="ingestion_text",
        task_acks_late=True,
        task_reject_on_worker_lost=True,
        worker_prefetch_multiplier=1,
        broker_connection_retry_on_startup=True,
        task_time_limit=3600,
        task_soft_time_limit=3300,
        timezone="UTC",
        enable_utc=True,
    )
    return app


celery_app = create_celery_app()


def target_queue(settings: Settings) -> str:
    if settings.visual_enabled and settings.visual_backend != "fixture":
        return "ingestion_visual"
    return "ingestion_text"
