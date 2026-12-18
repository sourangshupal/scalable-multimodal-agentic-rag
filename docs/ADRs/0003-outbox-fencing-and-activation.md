# ADR 0003 — PostgreSQL active pointer, transactional outbox and fencing-based activation

Status: Accepted (M1–M2).

Context: Redis/Qdrant are derived stores; Celery is at-least-once; cross-store transactions are impossible.

Decision: Upload admission creates document/version/job/outbox rows in one PostgreSQL transaction (document row/advisory lock for version allocation). The dispatcher claims outbox rows with `FOR UPDATE SKIP LOCKED` leases and only marks published after send. Workers claim jobs with row-locked leases and monotonic `fencing_token`; stage progress is persisted in the job ledger; every mutation that could publish (staging, verification, activation) checks the current fence. `complete_activation` locks the document, job and version rows, rejects stale fences, refuses activation when the document is deleted or a newer desired version exists (marking the earlier revision SUPERSEDED/NOT_DESIRED), switches `active_version_id` and marks the old active version SUPERSEDED atomically, and emits an outbox activation event. Staged Qdrant points are invisible until the pointer switch because every query filter is PG-derived. Retries are PG/outbox-driven with exponential backoff and jitter; manual retry resets the job to QUEUED.

Consequences: Crash/duplicate delivery converges to one valid activation; deterministically-ID'd points make reruns idempotent; reconciler requeues expired leases, cancels stale staged versions and purges retained versions.
