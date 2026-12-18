from __future__ import annotations

import os
import signal
import time
from collections.abc import Callable

import structlog

from rag.config import Settings, get_settings
from rag.storage import repositories as repo
from rag.workers.celery_app import celery_app, target_queue

logger = structlog.get_logger(__name__)

StopFlag = list[bool]


def _default_sender(settings: Settings) -> Callable[[str, str], None]:
    queue = target_queue(settings)

    def sender(task_name: str, job_id: str) -> None:
        celery_app.send_task(task_name, args=[job_id], queue=queue)

    return sender


def process_outbox_once(
    settings: Settings,
    session_factory,
    *,
    sender: Callable[[str, str], None] | None = None,
    owner: str | None = None,
    limit: int = 20,
) -> int:
    owner = owner or f"dispatcher-{os.getpid()}"
    sender = sender or _default_sender(settings)
    session = session_factory()
    try:
        rows = repo.claim_outbox_batch(session, owner, limit, settings.outbox_lease_seconds)
        processed = 0
        for row in rows:
            try:
                payload = row.payload or {}
                job_id = str(payload.get("job_id") or row.aggregate_id)
                if row.event_type == "ingestion.requested":
                    sender("rag.ingest_version", job_id)
                repo.mark_outbox_published(session, row.id, owner)
                processed += 1
            except Exception as exc:  # noqa: BLE001
                logger.warning("outbox_publish_failed", outbox_id=str(row.id), error=type(exc).__name__)
                backoff = min(60.0, 2.0 ** min(int(row.attempts or 1), 5))
                repo.mark_outbox_error(session, row.id, owner, type(exc).__name__, backoff)
        return processed
    finally:
        session.close()


def dispatcher_loop(stop: StopFlag | None = None, *, poll_interval: float = 0.5, reconcile_every: float = 60.0) -> None:
    stop = stop if stop is not None else [False]
    settings = get_settings()
    from rag.ingestion.reconcile import reconcile_all
    from rag.runtime import build_runtime

    runtime = build_runtime(settings)
    last_reconcile = 0.0
    while not stop[0]:
        try:
            processed = process_outbox_once(settings, runtime.session_factory)
            now = time.monotonic()
            if now - last_reconcile >= reconcile_every:
                try:
                    summary = reconcile_all(runtime)
                    logger.info("reconcile_cycle", **summary)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("reconcile_failed", error=type(exc).__name__)
                last_reconcile = now
            if processed == 0:
                time.sleep(poll_interval)
        except Exception:  # noqa: BLE001
            logger.exception("dispatcher_loop_error")
            time.sleep(max(1.0, poll_interval))


def _main() -> None:
    stop: StopFlag = [False]

    def _handle(signum, frame):  # noqa: ANN001
        stop[0] = True

    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)
    dispatcher_loop(stop)


if __name__ == "__main__":
    _main()
