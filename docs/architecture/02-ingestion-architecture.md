# 2 · Data ingestion & incremental indexing architecture

```mermaid
flowchart TD
    A[POST /documents or /documents/id/versions] --> B[Stream upload to temp file + hash/size/format validation]
    B --> C{Existing blob + same source + same parser/chunker/index fingerprints?}
    C -- READY --> X[200 exact_reuse, no new jobs/points]
    C -- in-flight --> Y[202 return existing job]
    C -- no --> D[MinIO put immutable source + PG transaction: document/version/job/outbox]
    D --> E[Dispatcher: claim outbox lease → Celery task with job_id only]
    E --> F[Worker: fenced claim of job]
    F --> G{Parse artifact cache hit for tenant+blob+parser_fp?}
    G -- yes --> H[Load Docling JSON + manifest + pages/tables/figures refs]
    G -- no --> I[Docling conversion PDF/DOCX/PPTX/HTML + OCR as needed]
    I --> J[Persist parse artifacts to immutable keys]
    J --> H
    H --> K[MinHash signature + Redis LSH candidates → duplicate_candidates advisory rows]
    K --> L[Structure-aware chunking HybridChunker → deterministic chunk IDs]
    L --> M[Multiset diff vs predecessor manifest]
    M --> N[Embed only missing exact inputs via verified embedding cache]
    N --> O[Delete old staged points, upsert version-scoped Qdrant points]
    O --> P[Write version manifest + verify counts/dimensions]
    P --> Q{Still desired + document active + fence held?}
    Q -- no --> R[Retire staged version, never activate]
    Q -- yes --> S[Atomic PG switch: version READY, old SUPERSEDED, active pointer, job SUCCEEDED]
```

## Stage details

### 1. Upload validation (security boundary)

`rag/security/upload.py` streams the upload to a bounded temp file while hashing; rejects oversize files (413), unsupported extensions (415), magic/extension mismatches, malformed PDFs (trailer + pypdfium2 page count + page cap), and OOXML zip bombs (entry count, compression ratio, uncompressed size, integrity). Nothing is parsed on the API event loop.

`rag/ingestion/service.py::admit_upload` owns one PostgreSQL transaction:
- `pg_advisory_xact_lock` per `(tenant, source_key)` plus document row lock for version allocation (`next_version`);
- exact reuse lookup across versions with matching `blob_id` + `parser_fp` + `chunker_fp` + `index_fp`:
  - READY → `200 exact_reuse=true`, **zero** new parse/embedding/point writes;
  - in-flight job → `202` returning the same version/job;
  - FAILED → return the failed record for explicit `POST /jobs/{id}/retry`;
- new version: `predecessor_version_id = active_version_id`, set `desired_version_id`, create `ingestion_jobs` row + `outbox` row + idempotency record (request digest → stored response locator; reused key with different bytes = 409).
- Same bytes under a different source (same tenant) reuse the blob, parse artifact cache and embedding cache, but get a distinct document/grant version/chunk rows/point IDs. Cross-tenant bytes are fully isolated.

### 2. Outbox + worker claiming

`rag/workers/dispatcher.py` claims outbox rows with `FOR UPDATE SKIP LOCKED` leases, sends only a `job_id` to Celery, and marks published after send (at-least-once). Workers claim jobs with row-lock leases and a monotonic `fencing_token`. Every stage boundary checks `job_fence_valid` + extends the lease; stage counters are persisted in `ingestion_jobs.progress` / `metrics`.

Retries are **PG-led**: transient failures (`TransientIngestionError`, storage/Qdrant/model transient errors) set `RETRYING` and enqueue a delayed outbox event with exponential backoff; permanent failures (parser/format/config) set `FAILED` with `failure_code` and never touch the active pointer. Cancellation is cooperative: the job state is checked between stages; an in-flight conversion may finish but cannot activate.

### 3. Docling parsing + artifact cache

`rag/ingestion/docling_pipeline.py` uses Docling's PDF pipeline (layout, reading order, table structure, page/figure image rendering, OCR auto-enabled) and format converters for DOCX/PPTX/HTML. Artifacts are immutable and keyed by tenant + blob hash + parser fingerprint:

```
tenants/{tenant}/blobs/{sha256}/source
tenants/{tenant}/parse/{sha256}/{parser_fp}/document.json          # full DoclingDocument
tenants/{tenant}/parse/{sha256}/{parser_fp}/normalized.txt
tenants/{tenant}/parse/{sha256}/{parser_fp}/manifest.json          # pages/tables/figures keys + hashes + warnings
tenants/{tenant}/parse/{sha256}/{parser_fp}/pages/{page}.png
tenants/{tenant}/parse/{sha256}/{parser_fp}/tables/{item_ref}.json # grid + cells + captions + bbox
tenants/{tenant}/parse/{sha256}/{parser_fp}/figures/{item_ref}.png
```

The parse manifest carries warnings (missing text layer, pages without rendered images); the system never fabricates missing content.

### 4. Near-duplicate discovery (advisory only)

`rag/ingestion/dedup.py`: normalize extracted text (NFKC + casefold + whitespace collapse; numbers/signs retained), build word 5-shingles (explicit short-doc policy), MinHash (`num_perm` default 128, fixed seed, explicit `affine32` scheme). Signatures are persisted as validated raw uint32 hashvalues + scheme fingerprint (never pickled). Redis LSH is namespaced `lsh:{tenant}:{scheme}:`; if Redis is lost, signatures in PG rebuild the index (`rebuild_lsh`). Candidates are stored in `duplicate_candidates` with estimated Jaccard and **never trigger automatic merge/delete**; same `source_key` is what defines versions.

### 5. Chunking & identity

`rag/ingestion/chunking.py` uses Docling `HybridChunker` with a HuggingFace tokenizer matching the embedding model (`BAAI/bge-m3` by default, `chunk_max_tokens=512`, `CHUNKER_BACKEND=deterministic` fallback without tokenizer downloads). Each chunk stores:
- display text and **contextualized embedding input** (heading path + content);
- `content_hash` (NFKC + whitespace collapse, numeric punctuation preserved) and `embedding_input_hash` (exact UTF-8 contextualized input);
- section path, page range, provenance (source item refs, bboxes), artifact ref, parent ref.
IDs are deterministic UUIDv5 over `(tenant, version, modality, ordinal, chunker_fp)` → stable, idempotent reruns, distinct points per version.

### 6. Incremental diff & embedding reuse

`rag/ingestion/diff.py::compare_multisets` compares predecessor vs new chunks as **multisets of `(content_hash, embedding_input_hash)`** (repeated paragraphs and moved chunks matter). Embeddings are cached in `embedding_cache` keyed by `(tenant, modality, model_fp, exact_input_hash)` with object checksum verification. Only missing exact inputs are encoded; unchanged chunks reuse cached vectors while still receiving new version-specific point IDs. Heading-only changes change the contextualized input hash → recomputed (covered by tests). Model/fingerprint changes create a new cache namespace/collection identity.

### 7. Verification & fenced activation

Before activation the worker writes `versions/{version_id}/manifest.json` and counts Qdrant points for `(tenant, version)` against expected counts (and visual counts when visual is enabled). `rag/ingestion/lifecycle.py::complete_activation` locks document, job and version rows, rejects stale fences, refuses activation if the document was deleted (CANCELLED) or a newer desired version exists (earlier revision marked SUPERSEDED/NOT_DESIRED — no rollback), marks the previous active version SUPERSEDED, flips `active_version_id`, completes the job and emits an outbox activation event in one transaction.

### 8. Reconciliation & retention

`rag/ingestion/reconcile.py` (CLI `make reconcile`, also called periodically by the dispatcher): requeues expired job leases via new outbox events, cancels stale staged versions (deleting their staged points), and purges expired superseded/cancelled versions and old query runs after `RETENTION_DAYS` — by exact tenant/version IDs, never by global hash alone — protecting versions still referenced by retained query runs.

## What the tests pin down

Exact reuse leaves zero new versions/jobs/points (A02); same bytes/new source reuses parse+embeddings with distinct points (A03); tenant isolation of artifacts/vectors/dedup candidates (A04); one-changed-paragraph diff = 4 unchanged + 1 added + 1 removed, 4 reused embeddings, 1 generated (A05–A07); latest-desired race + stale fence rejection (A12/A13); crash-after-staging rerun is idempotent (A11); permanent/transient failure classification and retry (A10); OCR scan extraction and incompatible-unit rejection (A18/A37).
