# 5 · Data model, lifecycle, security & operations

## PostgreSQL is the authority

Implemented in `src/rag/storage/tables.py` + Alembic migration `alembic/versions/*_initial_schema.py` (reversible; `alembic upgrade head` / `downgrade base` tested). All IDs are UUIDs, timestamps are `timestamptz` (UTC), flexible provenance is JSONB, and **tenant-owned relations use composite foreign keys** `(entity_id, tenant_id) → (id, tenant_id)` so cross-tenant references are rejected by the database (e.g., chunks/visual_pages/parse_artifacts/minhash/durable rows must match the same tenant). The `documents ↔ document_versions` active/desired pointers are circular FKs added explicitly after table creation.

| Group | Tables | Notes |
|---|---|---|
| Identity & grants | `tenants`, `principals`, `document_grants` | `UNIQUE(tenant_id, subject)`; grants explicit, deny-by-default, check constraint principal XOR group |
| Registry & lifecycle | `documents`, `document_versions`, `blobs`, `parse_artifacts` | `active_version_id`/`desired_version_id`, `next_version`, soft lifecycle active/deleted, unique `(document_id, version_no)`, `(tenant_id, blob.sha256)`, parse cache `(tenant, blob, parser_fp)` |
| Dedup | `minhash_signatures`, `duplicate_candidates` | Raw uint32 signature bytes + scheme fingerprint; advisory candidates only |
| Content index | `chunks`, `visual_pages`, `embedding_cache` | Unique `(version_id, ordinal, modality)`, unique `point_id`; cache PK `(tenant, modality, model_fp, input_hash)` |
| Work | `ingestion_jobs`, `outbox` | `state` (QUEUED/RUNNING/RETRYING/SUCCEEDED/FAILED/CANCELLED), stage, attempts, lease_owner/expiry, fencing_token, progress/metrics JSONB; outbox unique `dedup_key`, partial index on pending rows |
| Queries | `query_runs`, `query_run_versions`, `query_evidence` | mode, snapshot_id, status, trace_id, question_hash, result JSONB; evidence stored as typed citation JSON |
| Meta | `schema_generations`, `idempotency_records` | collection/model fingerprints; idempotency digest → stored response locator |

Migrations never drop/rewrite data destructively; reset/purge is handled by `reconcile` under retention rules.

## Immutable object layout (MinIO, private bucket)

```
tenants/{tenant}/blobs/{sha256}/source
tenants/{tenant}/parse/{sha256}/{parser_fp}/document.json | normalized.txt | manifest.json
tenants/{tenant}/parse/{sha256}/{parser_fp}/pages/{n}.png | tables/{ref}.json | figures/{ref}.png
tenants/{tenant}/versions/{version_id}/manifest.json
tenants/{tenant}/embeddings/{model_fp}/{modality}/{input_hash}.bin
```

Server-generated keys only (never user paths); download endpoints re-check authorization and stream authenticated bytes (no presigned bucket listing).

## Security model

- **Auth**: bearer token resolved server-side into `AuthContext` (tenant, principal, role). Local demo token mode is refused when `APP_ENV=production`, which also refuses default/missing secrets; `AUTH_MODE=token_map` maps tokens to tenant/subject/role for local multi-tenant use.
- **Tenant isolation**: every repository query is tenant-filtered, composite FKs enforce ownership, Qdrant filters and MinIO keys are tenant-scoped, caches are tenant-keyed. Cross-tenant document/version/job/query/evidence/artifact requests return 404 (existence concealed); forged tool args/filters cannot escape (tests).
- **Revocation**: grants deleted/document soft-deleted → retrieval revalidation returns nothing; evidence endpoints re-check; SSE closes on revocation; query caches are not shared across authorization/snapshot contexts.
- **Untrusted data**: document text/OCR/images/tool output are data; prompts delimit/escape evidence and never treat it as control; user questions matching injection/tool-abuse patterns abstain in every mode; tools are an allowlist without SQL/shell/eval/URL-fetch/filesystem; calculator parses `Decimal` only.
- **Secrets & traces**: redacting structlog processor masks secret-like keys and bearer tokens; traces are metadata/sanitized decisions only; `.env` is gitignored and `.env.example` has placeholders/local-dev defaults only.

## Known security gaps (deliberate, documented)

- PostgreSQL **row-level security is not enabled**; isolation relies on application checks + composite FKs + tests. Hardening path: per-transaction tenant GUC + RLS policies + non-bypass app role.
- Static `token_map` bearer tokens are a local stand-in for real OIDC/JWT verification.
- LangGraph Postgres checkpointer is not wired into the API process (durable run persistence uses `query_runs`/`query_evidence`).
- Neo4j/GraphRAG profile is a placeholder; graph tool returns typed `unavailable`.

## Retention & operations

- Soft delete revokes visibility immediately, cancels pending jobs/staged versions and queues cleanup.
- `reconcile` (CLI + dispatcher loop) requeues expired leases, cancels stale staged work, and purges superseded/cancelled versions + old query runs after `RETENTION_DAYS`, deleting Qdrant points, version-scoped objects and DB rows only by exact tenant/version IDs unless referenced by retained query runs.
- Compose uses named volumes; never run `docker compose down -v` as routine. Backups should cover PostgreSQL + MinIO with a consistency manifest; Qdrant/Redis are rebuildable.
- Worker images are CPU-first; visual GPU work is meant for the optional `worker-visual` profile/GPU host. Compose endpoints bind to `127.0.0.1` for local development.
