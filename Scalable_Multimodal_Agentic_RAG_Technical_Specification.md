# Scalable Multimodal Agentic RAG
## Technical implementation specification and coding-agent execution plan

**Revision:** 1.0 — 17 December 2026  
**Audience:** Python engineers and terminal coding agents (Claude Code, Codex, Kimi Code, Command Code)  
**Target:** A reproducible webinar demonstration and a foundation for production engineering.  
**Runtime:** Python 3.13, managed with uv; local deployment with Docker Compose.

This is an implementation brief, not a claim that the application or its benchmarks already exist. All model and service versions must be resolved, smoke-tested and locked during milestone M0. Numeric thresholds are starting configurations, not measured performance guarantees.

---

## 1. Objective and definition of success

Build a knowledge assistant that (1) ingests real heterogeneous documents without repeatedly paying for identical content, (2) retrieves text and native visual evidence, (3) uses agents only where planning or iterative search is valuable, (4) provides defensible source citations, and (5) records quality, latency and cost.

The demonstration must show differences between naive RAG, advanced RAG and agentic RAG on the same corpus, with visible runtime traces and an actual incremental document update.

### 1.1 Scope

| Priority | Capability |
|---|---|
| P0 | Upload PDFs, DOCX, PPTX and HTML; Docling artifacts; SHA-256 exact reuse; Datasketch near-duplicate candidates; PostgreSQL lifecycle; MinIO storage; asynchronous ingestion with Celery/Redis; dense+sparse Qdrant retrieval; reranker; LangGraph bounded workflow; FastAPI and Streamlit; citations; Docker Compose; tests |
| P1 (webinar target) | Native visual page retrieval with ColPali; charts/tables; deterministic fast route and agentic route; version comparisons; parallel retrieval; corrective loop; Langfuse traces; RAGAS evaluation and three-mode benchmark |
| P2 (extensions) | Selective Neo4j GraphRAG, graph/entity extraction, MCP tools, web connectors, multi-agent teams, persistent user memory, distributed production deployment |

**Non-goals:** Reimplementing database internals; indexing every graph entity; arbitrary SQL execution; general web scraping; autonomous actions outside the knowledge base; training embedding models; Kubernetes; achieving a claimed throughput without measurement.

### 1.2 Demo scenario and corpus

Use public company annual reports across years (e.g., Microsoft and Alphabet) or openly licensed reports, plus two **clearly labeled synthetic** revisions of a policy document and one scan/chart-only PDF fixture. Maintain a manifest including origin URL, publication date, license/usage notes, SHA-256, and expected pages. No private financial records. Do not imply synthetic revisions are official company publications.

Prepare 10–30 real documents and 6–10 small synthetic fixtures. Use a larger synthetic metadata/chunk load test separately; do not present it as real document ingestion throughput. Keep raw artifacts local or in a private MinIO bucket, with sources attributed.

### 1.3 Required live demo queries

1. Simple lookup with an exact policy identifier: show dense vs sparse vs hybrid ranking.
2. Compare two years' reported values: decompose into year-specific evidence and calculate deterministically; preserve currency/unit and fiscal year.
3. Ask about a chart whose relevant evidence is not in the surrounding text: retrieve original page images and answer with a VLM.
4. Ask a compound question spanning two documents and a chart: route tools, find a missing subanswer, retry, then cite evidence.
5. Upload the same file again, then a revised synthetic policy; show exact reuse, near-duplicate candidate, changed chunks, new active version and old-version citations.
6. Ask an unanswerable question; demonstrate explicit insufficient-evidence response.
7. Optional: compare a graph relationship question with and without Neo4j.

---

## 2. Architecture and design decisions

### 2.1 Component overview

```mermaid
flowchart TB
    U[Streamlit UI] --> API[FastAPI]
    API --> PG[(PostgreSQL: registry and authority)]
    API --> OBJ[(MinIO: source and artifacts)]
    API --> O[Transactional outbox dispatcher]
    O --> R[(Redis broker)]
    R --> W[Celery ingestion workers]
    W --> OBJ
    W --> D[Docling parsing and chunking]
    D --> C[Datasketch candidate matching and chunk diff]
    C --> E[Text/sparse/visual embedding services]
    E --> Q[(Qdrant versioned collections)]
    W --> PG
    API --> A[LangGraph orchestrator]
    A --> T[Authorized retrieval tools]
    T --> PG
    T --> Q
    T --> OBJ
    T --> RR[Cross-encoder reranker / VLM]
    A --> LLM[LLM provider adapter]
    A --> LF[Langfuse tracing]
    W --> LF
    EV[RAGAS and custom evaluation runner] --> API
```

### 2.2 Architectural invariants

- PostgreSQL owns identities, lifecycle, active version pointers, grants, job states, parser/model fingerprints and manifests. Redis and Qdrant are derived indexes, not sources of truth.
- Raw files, structured Docling JSON, rendered pages, table exports, image crops and embedding cache artifacts are immutable MinIO objects. Tenant-scoped object keys; private bucket; integrity hashes.
- Qdrant stores distinct point IDs for each document version, even if vectors are reused. This preserves provenance and prevents deleting one document from accidentally deleting another's evidence.
- Do not commit a database transaction while waiting on Docling, embeddings, object storage or a model API.
- Index all required evidence for a staged revision, verify manifest/counts, then activate it atomically in PostgreSQL. No half-indexed revision becomes query-visible.
- Every retrieval request resolves authorized version IDs from PostgreSQL; every hit is revalidated against current grant, deletion and chosen version before text/image crosses the model boundary.
- Every model interaction is mediated by an adapter and budget-aware orchestration. An LLM does not get database credentials or an arbitrary shell.
- Store source citations as typed evidence identifiers, not invented URLs or page numbers generated by the model.
- Both file content and returned tool content are untrusted data. Keep them separate from control instructions.
- Prefer a modular monolith; API, ingestion worker, model services and UI are independently deployable. No mandatory microservices sprawl.

### 2.3 Decision register

| Decision | Chosen approach | Trade-off / follow-up |
|---|---|---|
| Lifecycle | PostgreSQL active pointer, immutable revisions | Cross-store coordination via idempotency/outbox, not distributed ACID |
| Exact duplicates | SHA-256 on source bytes per tenant | Same bytes may have separate logical source identity and permissions |
| Near duplicates | Datasketch MinHashLSH over normalized extracted text | Approximate candidates only; never authoritative version linking or auto-discard |
| Text indexing | Named dense + sparse vectors in Qdrant | Separate indexes from visual pages |
| Visual indexing | ColPali-compatible page multivectors | Heavier compute/storage; optional GPU profile |
| Chunking | Docling HybridChunker with preserved structure | Use tokenizer matched to embedding model |
| Agent | LangGraph with explicit state, conditional edges and budget | Single orchestrator initially |
| Work execution | Celery with Redis and PostgreSQL jobs/outbox | At-least-once effects; idempotent processing |
| Provider | Configurable LLM/VLM endpoints, local or hosted | No one vendor required; model availability must be tested |
| Graph | Optional feature flag and tool interface | Core tests run with graph disabled |

---

## 3. Technology stack and compatibility gates

| Layer | Required / recommended implementation |
|---|---|
| Runtime | Python 3.13.x, uv, pyproject.toml, uv.lock |
| API | FastAPI, Pydantic v2, Uvicorn; async I/O where useful |
| SQL | PostgreSQL, SQLAlchemy 2, psycopg 3, Alembic |
| Object store | MinIO S3-compatible API; boto3 or compatible client |
| Duplicate detection | hashlib SHA-256; datasketch MinHash, LeanMinHash, MinHashLSH with Redis backend |
| Parsing | Docling, DoclingDocument, HybridChunker; supported OCR engine chosen in M0 |
| Dense/sparse | BGE-M3 dense + sparse lexical weights via compatible FlagEmbedding adapter, or a separately pinned sparse encoder such as FastEmbed BM25 |
| Text rerank | BGE reranker v2 M3 or compatible cross-encoder |
| Vector DB | Qdrant + qdrant-client |
| Visual | ColPali and compatible processor/checkpoint, or validated ColQwen-family adapter; native page query embeddings |
| Model serving | Provider adapter for chat/structured output and VLM; worker-local or separate model service |
| Agent | LangGraph, optional PostgreSQL checkpointer; LangChain integrations only as necessary |
| Queue/cache | Redis + Celery; separate logical instances or isolated namespaces, policies and credentials |
| Traces | Langfuse SDK using hosted endpoint or officially documented self-host stack; OpenTelemetry-compatible context where useful |
| Evaluation | RAGAS plus retrieval, citation, trajectory and system metrics implemented locally |
| UI | Streamlit; calls API only |
| Tests | pytest, pytest-asyncio, httpx, Ruff, mypy or pyright, testcontainers or Compose integration fixtures |
| Deployment | Docker Compose, CPU core profile, visual/GPU and optional graph/observability profiles |

### 3.1 Dependency rules

- Run `uv python install 3.13`, `uv python pin 3.13`, set `requires-python = ">=3.13,<3.14"`.
- Commit `.python-version` and `uv.lock`; use `uv sync --locked` and `uv run` in CI. Pin container image releases or digests, never `latest`. Record resolved model checkpoint revisions, tokenizer revisions and pipeline hashes.
- Core modules must import without GPU extras. Define optional extras/groups for visual, graph, evaluation, dev. Verify wheel availability (Torch, OCR, Tokenizers, SciPy, Docling) on target OS/architecture. Use supported worker/container for an incompatible accelerator-specific dependency through a typed service boundary rather than silently changing the main runtime. Record and get approval for any runtime exception.
- Validate CPU and target GPU/CUDA combinations separately. No unsafe deserialization (`trust_remote_code=False` unless reviewed); pin/checksum downloaded models; prefer safetensors where supported. Document model licenses and redistribution rights.
- Agent must consult official component docs for exact current imports and query syntax. Do not invent version numbers or pretend successful hardware testing. Use feature tests for Qdrant hybrid/multivector queries, Docling exports, LangGraph conditional edges, Datasketch serialization, Celery retry behavior and Langfuse/RAGAS integration.
- No model download on a live API request. Provide `make models` prewarm step.

---

## 4. Repository layout

```text
scalable-agentic-rag/
├── AGENTS.md                     # coding-agent operating instructions
├── README.md                     # setup, demo commands, architecture
├── pyproject.toml
├── uv.lock
├── .python-version
├── .env.example
├── .gitignore
├── compose.yaml
├── Makefile
├── docker/                       # api, worker, model, UI Dockerfiles
├── config/                       # typed configuration defaults, model manifests
├── alembic/                      # database migrations
├── docs/                         # ADRs, API examples, runbook, webinar
├── scripts/                      # bootstrap, seed, reconcile, benchmark, demo
├── src/rag/
│   ├── config.py
│   ├── domain/                   # identities, evidence types, ports
│   ├── storage/                  # PG repositories, S3, Qdrant, Redis, outbox
│   ├── ingestion/
│   │   ├── fingerprint.py
│   │   ├── normalize.py
│   │   ├── dedup.py
│   │   ├── docling_pipeline.py
│   │   ├── extract_artifacts.py
│   │   ├── chunking.py
│   │   ├── diff.py
│   │   ├── indexer.py
│   │   ├── lifecycle.py
│   │   └── reconcile.py
│   ├── models/                   # embedding, rerank, LLM, VLM adapters
│   ├── retrieval/                # filters, dense, sparse, hybrid, visual, parent
│   ├── agents/                   # state, planner, tools, grade, graph, verify
│   ├── security/                 # auth, grants, upload limits, redaction
│   ├── observability/            # tracing, metrics, logging
│   ├── workers/                  # Celery tasks, dispatcher and queue config
│   ├── api/                      # route modules, schemas, dependencies
│   └── eval/                     # dataset, metrics, runner, comparison report
├── ui/streamlit_app.py
├── data/manifest.json            # public sources; tracked without large files
├── evals/golden.jsonl
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── e2e/
│   ├── security/
│   └── fixtures/
└── artifacts/                    # locally generated reports, ignored
```

Enforce dependency direction: domain contracts → adapters; orchestration calls ports; UI calls HTTP; no UI importing storage internals. Use test fakes for models, but run separately labeled real-model smoke tests.

---

## 5. Configuration and infrastructure

### 5.1 Environment contract

Use Pydantic Settings; refuse missing production secrets. `.env.example` contains placeholders only.

```dotenv
APP_ENV=local
DATABASE_URL=postgresql+psycopg://rag:CHANGE_ME@postgres:5432/rag
REDIS_BROKER_URL=redis://redis-broker:6379/0
REDIS_CACHE_URL=redis://redis-cache:6379/0
REDIS_LSH_URL=redis://redis-cache:6379/1
QDRANT_URL=http://qdrant:6333
QDRANT_API_KEY=
MINIO_ENDPOINT=http://minio:9000
MINIO_ACCESS_KEY=
MINIO_SECRET_KEY=
MINIO_BUCKET=rag-private
LLM_BASE_URL=
LLM_API_KEY=
LLM_MODEL=
VLM_BASE_URL=
VLM_API_KEY=
VLM_MODEL=
DENSE_MODEL_ID=BAAI/bge-m3
SPARSE_MODEL_ID=
RERANKER_MODEL_ID=BAAI/bge-reranker-v2-m3
VISUAL_MODEL_ID=
VISUAL_ENABLED=false
GRAPH_ENABLED=false
LANGFUSE_HOST=
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
TRACE_CONTENT=false
MAX_UPLOAD_BYTES=52428800
MAX_PDF_PAGES=250
MAX_AGENT_STEPS=12
MAX_RETRIEVAL_ROUNDS=3
MAX_TOOL_CALLS=10
QUERY_DEADLINE_SECONDS=60
```

Make configurable per environment: collection generation names, dimensions, model revisions, tokenizer budget, OCR strategy/languages, embedding batch size, LSH scheme/seed/threshold, rate limits, timeouts, concurrency, retention, token/cost budgets, trace sampling. Configuration fingerprints must be deterministic canonical JSON hashes excluding secrets and transient batch settings.

### 5.2 Compose services

| Service | Role and requirements |
|---|---|
| postgres | Durable volume, readiness check, least-privilege roles (app/migrator) |
| qdrant | Durable volume, private network, payload indexes |
| minio + init | Durable volume; idempotent creation of private bucket/policies |
| redis-broker | Durable broker with no eviction; separate from evictable cache |
| redis-cache | Cache + LSH; non-evictable LSH or separate instance for reliable candidate lookup; rebuild from PG |
| migrate | One-shot Alembic upgrade and collection/bucket bootstrap |
| api | FastAPI readiness, depends on successful migrations |
| dispatcher | Poll PG outbox with leased claiming; Celery enqueue |
| worker-text | Celery CPU worker for parsing/indexing; bounded process concurrency |
| worker-visual | Optional accelerated queue worker; device isolation, model prewarm |
| ui | Streamlit API client, only UI/API published on localhost by default |
| langfuse | Configure external endpoint in core; optionally deploy official full self-host dependencies in separate profile |
| neo4j | Optional graph profile; disabled by default |

Service health checks must test services, not just process existence. API liveness does not depend on GPU; readiness checks core SQL/object store/vector DB and broker availability. Optional visual/graph tool health is surfaced separately. Shut down workers gracefully; persistent named volumes; never run `docker compose down -v` as a routine command. Keep all infrastructure endpoints private except explicit local development ports.

### 5.3 Developer interface

Implement commands `make bootstrap` (uv sync, env checks), `make up`, `make migrate`, `make models`, `make seed`, `make test`, `make integration`, `make eval`, `make demo`, `make reconcile`, `make down`. README describes initial setup, hardware selection, model credentials, offline fixture mode, GPU profile and common troubleshooting.

---

## 6. PostgreSQL schema

Use UUIDs, timestamptz in UTC, foreign keys, check constraints, JSONB for flexible provenance, unique constraints and indexes. Composite tenant-aware foreign keys (or equivalent database-enforced ownership) are required for all tenant-owned relations; do not rely on UUID secrecy. Define migrations and seed data; schema below specifies logical types and invariants, not copy-paste complete DDL.

| Table | Fields / constraints |
|---|---|
| tenants | id UUID PK, name, created_at |
| principals | id UUID PK, tenant_id FK, subject, role; UNIQUE(tenant_id, subject) |
| documents | id UUID PK, tenant_id FK, source_key TEXT, title, mime_type, active_version_id nullable FK, desired_version_id nullable FK, next_version INTEGER, lifecycle (active/deleted), created_at, updated_at, deleted_at; UNIQUE(tenant_id, source_key) |
| document_grants | tenant_id, document_id, principal_id or group_id, permission (read/manage), created_at; UNIQUE for each grant subject |
| blobs | id UUID PK, tenant_id, sha256 CHAR(64), byte_size BIGINT, object_key TEXT, state (ready/pending/quarantined), mime_type, created_at; UNIQUE(tenant_id, sha256) |
| document_versions | id UUID PK, tenant_id, document_id, version_no INT, blob_id, parser_fp, chunker_fp, index_fp, status, predecessor_version_id nullable, manifest_key, parsed_artifact_key, expected_text_points, expected_visual_points, visual_status, created_at, indexed_at, activated_at, superseded_at, failure_code; UNIQUE(document_id, version_no) |
| parse_artifacts | id UUID PK, tenant_id, blob_id, parser_fp, docling_json_key, normalized_text_key, manifest_key, status, created_at; UNIQUE(tenant_id, blob_id, parser_fp) |
| minhash_signatures | tenant_id, version_id, scheme_fp, signature BYTEA, shingle_count, normalized_hash, created_at; PK(version_id, scheme_fp) |
| duplicate_candidates | tenant_id, version_id, candidate_version_id, scheme_fp, estimated_jaccard, confirmed_jaccard nullable, review_status; PK(version_id,candidate_version_id,scheme_fp) |
| chunks | id UUID PK, tenant_id, document_id, version_id, ordinal, modality, section_path JSONB, page_start, page_end, content_hash, embedding_input_hash, text TEXT, provenance JSONB, parent_ref, artifact_key nullable, point_id UUID; UNIQUE(version_id,ordinal,modality); UNIQUE(point_id) |
| visual_pages | id UUID PK, tenant_id, document_id, version_id, page_no, image_key, image_sha256, dimensions JSONB, point_id UUID, model_fp; UNIQUE(version_id,page_no,model_fp) |
| embedding_cache | tenant_id, modality, model_fp, input_hash, object_key, dimension, dtype, checksum, created_at; PK(tenant_id, modality, model_fp, input_hash) |
| ingestion_jobs | id UUID PK, tenant_id, document_id, version_id, idempotency_key, state, stage, progress, attempts, lease_owner, lease_expires_at, fencing_token BIGINT, last_error_code, created_at, started_at, finished_at, metrics JSONB; UNIQUE(tenant_id,idempotency_key) |
| outbox | id UUID PK, tenant_id, event_type, aggregate_id, dedup_key, payload JSONB, available_at, attempts, published_at, lease_owner, lease_expires_at, last_error_code; UNIQUE(dedup_key) |
| query_runs | id UUID PK, tenant_id, principal_id, mode, snapshot_id, status, trace_id, question_hash, usage JSONB, created_at, completed_at |
| query_run_versions | run_id, tenant_id, document_id, version_id; PK(run_id,document_id,version_id) |
| query_evidence | run_id, tenant_id, evidence_id, version_id, source_kind, source_ref, citation_json, created_at; PK(run_id,evidence_id) |
| schema_generations | generation_id, modality, collection_name, model_fp, index_fp, status, created_at |

`document_versions.status`: RECEIVED, PROCESSING, STAGED, READY, SUPERSEDED, FAILED, CANCELLED. Document lifecycle and active pointer are separate from status. Job state: QUEUED, RUNNING, RETRYING, SUCCEEDED, FAILED, CANCELLED. Stage: fingerprint, parse, dedup, chunk, embed, index, verify, activate, cleanup.

Additional rules:
- Active/desired pointers must reference versions of the same tenant/document. Allocate version_no under document row lock. Distinguish source_key (stable logical source, never just filename) from immutable blob.
- Nullable FK design for initial document creation; validate with composite uniqueness and constraints. `ON DELETE RESTRICT` for referenced content until retention cleanup. Prefer soft deletion, followed by explicit authorized purge.
- Unique source identity and idempotency key do not silently turn unrelated similar documents into versions.
- Grants for user/group are explicit; deny by default. In demo, seed read/manage grants to the owner; implement group membership if group grants are enabled.
- Index documents(tenant_id, lifecycle), versions(document_id, status), chunks(version_id, ordinal), grants(principal_id, document_id), jobs(state, lease_expires_at), outbox(available_at) WHERE published_at IS NULL.
- Enable row-level security where practical, with per-transaction authenticated tenant context and non-bypass application role; workers use narrowly scoped role and explicit tenant checks. Add cross-tenant integration tests.
- Query traces retain IDs and redacted statistics by default; do not persist raw prompts or excerpts indefinitely.

---

## 7. Object storage and document contracts

Use keys generated by server, never user paths:

```text
tenants/{tenant_id}/blobs/{sha256}/source
tenants/{tenant_id}/parse/{sha256}/{parser_fp}/document.json
tenants/{tenant_id}/parse/{sha256}/{parser_fp}/pages/{page_no}.png
tenants/{tenant_id}/parse/{sha256}/{parser_fp}/tables/{item_ref}.json
tenants/{tenant_id}/parse/{sha256}/{parser_fp}/figures/{item_ref}.png
tenants/{tenant_id}/versions/{version_id}/manifest.json
tenants/{tenant_id}/embeddings/{model_fp}/{modality}/{input_hash}.bin
```

Persist artifact hashes, schema version, original source URI, effective parse/model configuration, image render scale, page mappings, and warnings. Use safe serialization (JSON, NumPy without pickle or validated tensor format); checksum on read. Download permissions must be rechecked; short-lived signed URLs or streamed authenticated bytes, never presigned bucket listing.

### 7.1 Canonical evidence contract

```python
class Evidence(BaseModel):
    evidence_id: UUID
    tenant_id: UUID
    document_id: UUID
    version_id: UUID
    kind: Literal["text", "table", "figure", "visual_page", "metadata", "graph"]
    title: str
    page_numbers: list[int]        # one-based original pages; empty if unavailable
    section_path: list[str]
    source_item_refs: list[str]
    bbox: list[BoundingBox]        # includes page, origin, units, page dimensions
    text: str | None
    artifact_id: str | None
    retrieval_tool: str
    rank: int | None
    score: float | None
    source_uri: str | None         # sanitized display URI; not an executable link
```

Define BoundingBox with left/top/right/bottom and coordinate convention, normalize consistently at UI boundary. Unknown pages/coordinates remain null/empty; never fabricate them. Source items may span pages. Evidence ID is stable within version. Raw vectors need not appear in API results. Scores from distinct retrievers are not comparable probabilities.

---

## 8. Ingestion pipeline and incremental indexing

### 8.1 Stage-by-stage algorithm

```mermaid
flowchart TD
    A[Receive upload; stream hash and validate] --> B[Resolve source and blob]
    B --> C{Same logical source and same pipeline fingerprints?}
    C -- yes --> X[Return existing ready version or in-flight job]
    C -- no --> D[Create desired version and job + outbox transaction]
    D --> E{Matching parse artifact exists?}
    E -- yes --> G[Load immutable artifacts]
    E -- no --> F[Docling conversion and artifact validation]
    F --> G
    G --> H[Normalized text shingles; LSH candidates]
    H --> I[Structure-aware chunks and visual pages]
    I --> J[Diff against predecessor and lookup cache]
    J --> K[Embed only missing inputs]
    K --> L[Upsert revision-specific points and verify manifest]
    L --> M{Still desired and document not deleted?}
    M -- yes --> N[Atomic active version switch in PG]
    M -- no --> Y[Do not activate; retire staged version]
    N --> O[Retention-aware cleanup and reconciliation]
```

### 8.2 Upload and exact deduplication

1. Authenticate and authorize document create/update. Stream to bounded temporary file while calculating SHA-256, sniff MIME, validate extension and size, scan/quarantine as needed. Do not load entire upload into RAM. Reject unsupported content, page excess, unsafe archives and malformed files with structured errors.
2. Resolve stable source_key (explicit client key or new UUID) and tenant-scoped blob. Store object with integrity hash; handle concurrent identical uploads with uniqueness and conditional creation; no cross-tenant blob leakage.
3. For identical bytes **and same logical source and pipeline fingerprints**, return existing ready version or active job (no new parsing, embedding or point creation). If prior matching job failed, support explicit retry. Identical bytes under another source create a distinct logical document and permissions but reuse eligible tenant-scoped artifacts and embeddings.
4. New version or forced reprocess: transactional create version, set desired_version_id, create job and outbox message. Source object already exists; orphan storage objects from failed transactions are reconciled after grace period.
5. Dispatcher claims events using row lock/lease, publishes job ID to Celery, marks published only after successful send. Crash after publish may duplicate tasks; worker effects remain idempotent.

### 8.3 Celery job execution and concurrency

- Send IDs, never raw document bytes. Workers claim job with lease and increment fencing token; a duplicate delivery either exits or resumes expired job. Heartbeat for long jobs; persist successful stages and artifact checksums.
- A stale worker may only write immutable temporary artifacts; publication/activation requires current lease/fencing token. Use revision-specific deterministic point IDs and serialize index writes per version; reconcile abandoned points. Separate text/visual queues and resource limits. Bound OCR/parser CPU and memory; kill hung subprocesses safely.
- Retry transient network/429/5xx errors with exponential backoff + jitter; default max 3 retries. Permanent parser/format/model configuration errors surface failure. Celery late acknowledgement if tasks are idempotent; test worker loss behavior and Redis visibility timeout relative to max runtime. PG job ledger is authoritative, not Celery result backend.
- On superseding upload, newest desired_version wins. Earlier completed revision cannot roll back a later desired pointer. Failed or cancelled pending revision leaves previously active revision readable. A manual retry/update is distinct from rollback authorization.
- Progress per stage and actual counters, no fabricated percentage. Cancellation is cooperative between stages, checked before publish; an in-process conversion may finish but cannot activate after cancellation.

### 8.4 Docling conversion

- Use PDF standard pipeline with layout, reading order, OCR as needed (choose tested engine/languages), table structure and image rendering enabled where needed. Use supported format-specific conversion for DOCX/PPTX/HTML; reject unsupported types explicitly.
- Keep full DoclingDocument JSON, extracted Markdown for inspection, structured element tree, text and tables, picture/page images, original references and bounding boxes. Markdown is a view, not canonical representation.
- Preserve captions, headings, hierarchy and reading order. Render pages once using fixed scale/DPI and color mode; retain actual dimensions and mapping to source page. Tables exported as structured cell JSON/CSV with headers, merged-cell information and units when present.
- Detect scans using available text layer/quality heuristics; OCR rather than duplicate embedded text; test extraction on scan fixture. Low confidence or failed page extraction creates warnings; never invent missing content.
- Use optional VLM descriptions on selected figures/charts. Mark machine-generated text distinctly, keep original image ref and model fingerprint. Descriptions are search aids, not quantitative ground truth.
- Persist artifacts under tenant + blob hash + parser fingerprint. Reprocess when Docling/pipeline/OCR/render configuration changes. Source bytes are immutable.

### 8.5 Datasketch near-duplicate design

Datasketch is candidate discovery, not document identity. It consumes normalized extracted text; therefore it generally runs after parsing, unlike byte SHA-256.

1. Unicode NFKC, collapse whitespace, normalize case for similarity only; retain numbers, negations, signs and meaningful punctuation. Do not use similarity-normalized text as authoritative evidence or embedding input.
2. Generate set of word 5-shingles (configurable); for fewer than 5 words, use explicit short-document policy (exact normalized hash or small shingle set); no signature for empty text. Charts/image-only revisions need image hashes and version identity; text similarity alone misses them.
3. Create MinHash with fixed seed, num_perm=128 initial, explicit scheme/hash config. Persist documented serialization or validated hash-value array with all parameters, package version and format version. Never unpickle untrusted sketches.
4. LSH initial threshold 0.85; namespace by tenant + normalization + scheme configuration. Redis-backed candidate index; persist sketches in PG and support rebuild on eviction/corruption/upgrade. Exclude self, deleted or disallowed candidates; limit lookup to tenant and enforce caller visibility before exposing results.
5. Estimate candidate similarity with compatible MinHash signatures; optionally calculate exact Jaccard over the normalized shingle sets for finalists. Record candidate links, no automatic merge/delete. Same source_key (or approved mapping) defines versions; near-duplicate result is advisory.
6. Store signature and enqueue index update idempotently; rebuild service scans compatible signatures. A failed LSH lookup may delay candidate UX but must not break exact version correctness. Tune threshold with labeled duplicate/nonduplicate fixtures. Record false positives and false negatives.

### 8.6 Structure-aware chunking

Use Docling HybridChunker with embedding tokenizer and contextualized chunk text. Initial target 350–600 tokens (cap at encoder-supported limits, including headings/special tokens); obey section boundary where possible. Oversized sections split deterministically using tokenizer; table rows split with repeated headers, units and shared table ID. Captions belong with referenced image/table. Chunk source provenance retains exact item references and pages, including noncontiguous references.

Store:
- original display text and canonical embedding input (heading path + content + relevant captions);
- SHA-256 of canonical content with minimally lossy normalization (preserve numeric punctuation, values, layout meaningful to tables);
- embedding_input_hash = SHA-256 over UTF-8 exact contextualized input;
- modality, ordinal, parent section ref, artifact ref, bbox and source item refs.

IDs: use UUIDv5 namespace and canonical encoded tuple (tenant, version, modality, ordinal/source item ref, chunker fingerprint). Different positions of identical content remain separate evidence records. Parent retrieval expands to bounded section content from version-specific artifacts, not arbitrary neighboring documents.

### 8.7 Incremental diff and embedding reuse

```python
# Algorithmic pseudocode: implement via domain ports.
old = load_active_predecessor_manifest(document_id)
new = build_manifest(parsed_artifacts, chunker_config)
diff = compare_multisets(old.items, new.items, key=content_hash)
for item in new.items:
    for encoder in required_encoders(item):
        key = (tenant_id, item.modality, encoder.fingerprint, item.exact_input_hash)
        vector = cache.get_verified(key)
        if vector is None:
            vector = encoder.embed(item.exact_input)
            cache.put_if_absent(key, vector)
        upsert_version_specific_point(item, encoder, vector)
validate_required_points(new)
activate_if_current(version_id, fencing_token)
```

Notes:
- Use multiset comparison, not set difference; repeated identical paragraphs matter. Classify unchanged, added, removed, and possible edited pairs by source item/section and alignment. Edited pairing is explanatory; actual embedding reuse depends on exact input hash and model fingerprint, never similarity.
- Content unchanged but changed heading/context means recompute text vector. Visual input uses exact rendered image hash and processor/model fingerprint; changed page number alone may reuse vector with new provenance.
- Model/version changes create new cache namespace and collection generation as necessary. Sparse weights that depend on corpus statistics require a consistent strategy; avoid mixing incompatible vocabularies/IDF fingerprints. If using Qdrant-managed IDF, configure deliberately and document behavior during staged versions.
- Count parse cache hits, candidate similarities, unchanged/added/removed items, embeddings reused/generated per encoder, points staged and retired. Cache races may duplicate computation but unique durable cache entry and deterministic indexing prevent duplicate effects.
- Do not promise zero reindexing: unchanged content may still require upserts for new version IDs. Distinguish vector computation saved from index writes and parsing saved.
- New image-only changes must produce new visual embeddings even if text MinHash is unchanged. Visual descriptions not required for native visual retrieval.

### 8.8 Activation consistency and cleanup

1. Upsert all required collection points with acknowledged completion; verify IDs/counts, model dimensions, artifact references, tenant/version payload and manifest checksums. Stage visibility only through PG pointer; no Qdrant `active=true` flag as sole authority.
2. Under PG document/job row lock, check desired_version_id, lifecycle, job fence, expected manifest and status. Mark new READY, update active pointer, mark old SUPERSEDED, complete job and emit activation event in same transaction.
3. Queries capture authorized active version IDs at start for snapshot consistency. Qdrant filter includes tenant and exact allowed version IDs; prefilters applied in every dense/sparse/visual branch. Before evidence leaves retrieval layer, check authorization again against current grants/deletion and snapshot membership. An in-flight query may continue using a previously active immutable version by policy; revocation/deletion always fails closed. Before emitting citation/results recheck grants and deletion.
4. Retain previous versions according to policy (e.g., 7 days demo, longer configurable) and protect in-flight query references with expiry. New default queries cannot retrieve obsolete version. Explicit historical query requires authorized version and retention. If revoked during execution, suppress answer and discard affected evidence; cannot undo already sent model requests.
5. Reconciler scans expired jobs/outbox, orphaned objects, incomplete staged versions and Qdrant manifest mismatches; retry/rebuild idempotently. Purge by exact tenant/version IDs, never global hash alone. Hard-delete only after retention and reference checks; revoke access immediately on logical delete. Rebuild indexes from PG + immutable artifacts with tested recovery script.

For very large authorized sets, partition or batch the version-ID filters and merge rankings with configured candidate depth; test recall and latency. Avoid unconstrained all-tenant search followed solely by post-filtering. A production optimization may maintain derived ACL/generation filters, but authoritative revalidation remains mandatory and publication races must be tested. Demo uses explicit allowed version filters.

---

## 9. Qdrant collections and advanced retrieval

### 9.1 Collection contracts

Separate text chunks and visual pages because their granularity and embedding shape differ. Resolve dimension from tested model output and store explicit fingerprints; fail if mismatched. Version collection generations so migrations can be staged, tested and rolled back without mixing incompatible vectors.

| Collection | Representation | Payload |
|---|---|---|
| rag_text_g1 | Named `dense` (cosine, dimension from encoder) and `sparse` (indices + weights) | tenant_id, document_id, version_id, chunk_id, kind, section_path, page_start/end, content_hash, model_fp, publication_date, artifact_ref |
| rag_visual_g1 | Named `page` multivector (per-patch embedding, MaxSim comparator; dimension from checkpoint) | tenant_id, document_id, version_id, page_id, page_no, image_hash, dimensions, artifact_ref, visual_model_fp |

Create keyword/payload indexes for tenant_id, document_id, version_id, modality and relevant date filters. For text HNSW start defaults, measure recall versus exhaustive search before quantization/tuning. For page multivectors start with exact MaxSim on a small corpus; avoid blindly indexing every patch with HNSW. At scale, use a separately validated page-level prefilter or candidate stage and MaxSim rerank, evaluate loss of recall. Use on-disk/storage quantization only after accuracy and resource measurements. Exact configuration must be validated against the locked Qdrant server/client.

No raw source text required in Qdrant payload; fetch authorized evidence from PostgreSQL/MinIO. Collection aliases or explicit generation mapping may be used; keep active collection generation in PG and match query model version to it. For model migration, rebuild to a new generation, test, then switch mapping; retain rollback window and avoid mixed-model results.

### 9.2 Retrieval implementations

```python
class RetrievalRequest(BaseModel):
    query: str
    snapshot_id: UUID
    modality: Literal["text", "table", "visual", "metadata"]
    limit: int = 8
    document_ids: list[UUID] | None = None
    date_from: date | None = None
    date_to: date | None = None
    section: str | None = None

class Retriever(Protocol):
    async def retrieve(self, request: RetrievalRequest,
                       auth: AuthContext, budget: RunBudget) -> list[Evidence]: ...
```

AuthContext is created server-side from verified identity; agent cannot supply tenant_id, raw ACLs or Qdrant filter objects. Resolve snapshot and intersect requested filters with caller's allowed versions. Enforce bounded limit, timeout and validated dates.

**Dense:** Encode query with matching query preprocessing and retrieve top 30 candidates using named dense vector.  
**Sparse:** Encode query with matching sparse encoder and retrieve top 30, preserving exact codes and numbers.  
**Hybrid:** Perform both with identical filters, fuse by reciprocal rank (e.g. RRF with explicit k=60 if supported, or local RRF using one-based ranks). Never sum raw cosine and sparse scores. RRF formula: score = sum over lists of 1/(k+rank), missing result contributes zero. Use deterministic tie break by point ID. Default fused depth 30.  
**Reranking:** Batch cross-encoder score for original query and candidate contextualized text, return top 8; cap per-input tokens, preserve citations. Fallback to fused ranking if timeout, mark degraded. Validate the number of candidates against actual latency/recall.  
**Parent expansion:** For selected chunks, bring compact surrounding section/table headers from same immutable version; enforce evidence token budget and authorization.  
**Metadata:** Filter via typed SQL queries for dates, titles, doc types, source versions; no arbitrary generated SQL.  
**Table retrieval:** Retrieve table summary/header through text search, load structured cells, select columns/rows with typed selectors and compute numeric operations in deterministic Python Decimal where appropriate. Preserve units, currency, fiscal periods, source table IDs. Reject incompatible units or missing values instead of guessing.

### 9.3 Native multimodal retrieval

1. Render document pages to images during ingestion. Pin rendering resolution/preprocessing and record page hashes.
2. Generate native ColPali-compatible visual page embeddings using a validated checkpoint and matching processor; store variable-length patch/token matrices as Qdrant multivectors. No requirement that the page be converted into a textual caption.
3. Encode text query using same checkpoint's query processor; score using compatible late-interaction MaxSim. Validate agreement with model's reference scoring on a small fixture and check padding masks/normalization. Fetch top 3–5 authorized pages, not all images.
4. When visual content is needed, supply original retrieved image(s) and text citations to a vision-capable generation adapter. Source crop may be included only if alignment with original page is known. The visual retriever is not itself a generative VLM.
5. Use a chart-only synthetic fixture with manually verified answer. Compare text-only retrieval, description-based retrieval, and native page retrieval separately. Do not call caption-based retrieval pure visual retrieval.
6. Visual failures must be visible as degraded capabilities. If visual evidence is required and visual path unavailable, abstain or clearly state limitations; do not silently substitute a fabricated figure interpretation.

### 9.4 Context engineering and deduplication

- Merge evidence across retrievers by version/evidence ID; collapse identical text for token efficiency while retaining all relevant source mappings. Keep conflicting revisions/values distinct.
- Rerank text within modality; do not directly compare raw MaxSim/text scores. Use per-tool budgets and rank-based fusion only where candidate identities are comparable; otherwise retain dedicated modality quotas.
- Default context budget ~6,000 text tokens plus 3 images; define actual model-specific token accounting in adapter. Reserve output budget (initial 1,200 tokens).
- Preserve direct quotes/snippets for claim verification, page refs, table cell values and source identity. Summarization is optional and must retain links to original evidence. Do not treat generated summary as verified fact.
- Context order: evidence supporting each planned subquestion together, strongest source first, contradictory evidence explicitly retained. Pass escaped data via structured tool messages, not system instructions.

---

## 10. Agentic RAG: LangGraph workflow

### 10.1 Three comparable execution modes

| Mode | Pipeline |
|---|---|
| baseline | Dense top-k → context → same answer LLM |
| advanced | Hybrid → rerank → parent/structured evidence as configured → answer |
| agentic | Complexity-aware route, typed plan, parallel tool dispatch, evidence assessment, corrective retrieval, synthesis and verification |

Use same underlying corpus, allowed snapshot, answer model, citation contract and evaluation questions. Mode differences should be config controlled, not three unrelated codebases. Default adaptive mode uses deterministic advanced path for simple questions and graph loop for complex ones; record selected path. Benchmark forced modes independently, plus optional adaptive production mode.

### 10.2 Graph state contract

```python
class AgentState(TypedDict):
    run_id: str
    question: str
    snapshot_id: str
    mode: str
    route: str
    plan: list[SubQuestion]
    pending_tasks: list[ToolTask]
    evidence: Annotated[list[Evidence], merge_by_evidence_id]
    grades: dict[str, EvidenceGrade]
    retrieval_round: int
    steps: int
    tool_calls: int
    token_usage: TokenUsage
    estimated_cost: Decimal
    deadline_at: str
    errors: Annotated[list[ToolError], append_errors]
    attempted_signatures: list[str]
    draft: AnswerDraft | None
    verification: VerificationResult | None
    status: str
```

AuthContext passed through secure runtime context/server lookup, not supplied by user/LLM; do not serialize credentials or byte images to checkpoints. Pydantic models for SubQuestion (id, question, expected evidence kind, dependency ids), ToolTask (id, tool enum, typed args, subquestion ID), EvidenceGrade (supported/missing/contradictory with evidence IDs and missing fact), AnswerDraft (claims and citations), VerificationResult (supported/unsupported/uncertain claims). Implement reducer functions and checkpointer with run-scoped thread ID; atomic merge for parallel branches. Manage cumulative budget in scheduler, not an independently mutable counter in each branch.

### 10.3 Graph flow

```mermaid
flowchart TD
    S[START: authorize, snapshot, initialize budget] --> R[Route query]
    R -->|Simple| F[Advanced retrieval fast path]
    R -->|Complex| P[Plan 1-4 subquestions]
    R -->|Unsupported| A[Abstain]
    F --> G[Grade evidence coverage]
    P --> T[Dispatch authorized tools concurrently]
    T --> M[Merge, deduplicate, rerank]
    M --> G
    G -->|Sufficient| C[Synthesize claims with citations]
    G -->|Missing, new useful search within budget| X[Rewrite or switch tool]
    X --> T
    G -->|Missing and exhausted| A
    C --> V[Verify claims and source IDs]
    V -->|Supported| Z[Return answer]
    V -->|Unsupported and budget allows one repair| Y[Remove or repair unsupported claims]
    Y --> V
    V -->|Unresolved| A
    A --> E[END with explicit limitations]
    Z --> E
```

### 10.4 Node behavior

| Node | Required behavior |
|---|---|
| initialize | Auth, eligible active snapshot, normalized query, run ID, budgets, tracing |
| route | Classify simple lookup, comparison, multimodal, historical, unsupported; structured output validated; rules handle obvious cases |
| plan | Produce maximum 4 actionable subquestions, identify modality and dependencies; validate DAG and tool allowlist; malformed plan falls back to safe hybrid lookup or abstention |
| dispatch | Run independent authorized tools with async semaphore (initial 3), per-tool timeout and atomic budget reservations; dependent tools wait for results; propagate correlation ID |
| merge | Deduplicate, rank, expand parents, preserve evidence and counterexamples; no untrusted tool instruction execution |
| grade | Evidence sufficiency per subquestion, citation availability, missing entities/years/units, conflicts; deterministic checks for structured data plus calibrated model grader |
| correct | Produce materially different search, change filters or tool where justified; canonical signature of tool+args prevents identical repeated attempts |
| synthesize | Answer only supported facts; structured claims with supplied evidence IDs; use calculator for arithmetic; distinguish partial results |
| verify | Verify existence and access of citations, entailment of each material claim and numeric consistency; model verification advisory, not proof; repair at most once |
| finalize | Recheck authorization and deadline; return completed, partial, insufficient_evidence, degraded or failed; record counters and trace |
 
### 10.5 Tools allowlist

| Tool | Required arguments | Result / behavior |
|---|---|---|
| search_documents | query, filters, limit | Hybrid+rereank text evidence; optional dense mode only for baseline |
| search_visual_content | query, filters, limit | Page evidence and validated artifact IDs |
| search_document_metadata | title/date/type filters | Authorized document/version summaries |
| retrieve_parent_section | evidence_id, max_tokens | Bounded version-specific section |
| query_structured_data | table_ref, column selectors, row filters, operation | Validated cell evidence and computation record |
| compare_document_versions | document_id, version_a, version_b | Authorized diff; explicit historical policy |
| calculate | numeric operands, enum operation, units | Decimal calculator; no eval, arbitrary code or SQL |
| search_knowledge_graph | entity/relation filters, hop_limit | Optional registered graph adapter |
 
Tool input/output schemas must be Pydantic and validated. Limit input length, number of filters, results, artifact bytes and graph hop count. Tools return typed errors: unavailable, timeout, invalid_input, forbidden (external message hides existence), insufficient_evidence, transient. Do not expose raw connection errors.

### 10.6 Budget and termination policy

Initial defaults: 3 retrieval rounds total (initial + 2 corrective), max 10 tool calls, 12 logical routing/planning/retrieval steps, 4 subquestions, 3 concurrent retrieval calls, 60-second wall deadline, model-specific input/output token ceiling and configurable absolute USD budget. Reserve tokens/cost before provider call where estimates available; if pricing unknown do not show invented costs. Use measured token usage and configured price schedule after call. All paths, including verification/repair, check remaining deadline and budgets; set separate LangGraph recursion limit as defense-in-depth above expected graph supersteps. Cancellation propagates to async tasks where supported; late results are ignored. A single unavailable modality does not make an unrelated simple text question fail.

### 10.7 Citation and response integrity

Generator returns structured `claims[{text,evidence_ids}]` plus prose assembled from validated claims; citations are server-rendered IDs (E1, E2...) linked to version/page/artifact. Validate that IDs come from current run, that cited pages exist, and that evidence remains authorized. Numeric calculations include inputs and source references. Unsupported claims removed or explicitly qualified; if essential claims unsupported, report insufficient evidence. Distinguish verified citation existence from semantic support (the latter requires human-calibrated evaluation). A confidence score, if exposed, must be empirically calibrated; otherwise show supported/partial/insufficient status.

### 10.8 Persistence and memory

Persist run state/checkpoints using configured PostgreSQL checkpointer and compatible schema. Use server-generated run/thread ID scoped to tenant and principal; retries resume safely with idempotent read-only tools and budget accounting. Store evidence references rather than large images in state. Recheck grants when loading checkpoint. Short session history can resolve follow-up queries but cannot override permissions or source truth. Long-term semantic/episodic user memory is optional and must have separate consent, namespace and deletion policies.

---

## 11. FastAPI contract (v1)

All paths under `/api/v1` unless health endpoints. Use OpenAPI and Pydantic schemas; generate documented examples. Auth uses verified bearer token or local demo token configured from environment; derive tenant/role on server. Local demo authentication must be explicitly disabled/changed for deployment outside localhost.

### 11.1 Endpoints

| Method/path | Contract / response |
|---|---|
| GET /health/live | 200 when process alive |
| GET /health/ready | 200 when core dependencies ready, otherwise 503; optional features separate |
| POST /documents | Multipart file, title, optional source_key; Idempotency-Key header; 202 with IDs or 200 for exact ready reuse |
| POST /documents/{id}/versions | Multipart new file, optional expected_active_version_id for conflict detection; 202 |
| GET /documents | Paginated authorized registry: title, active version, lifecycle, status |
| GET /documents/{id} | Authorized metadata and versions |
| GET /documents/{id}/versions/{version_id} | Version status, manifest counters and warnings |
| GET /documents/{id}/versions/{version_id}/diff?against={id} | Added/removed/reused chunks and visual pages; authorized historical reads |
| DELETE /documents/{id} | 202; revoke visibility immediately, enqueue retention-aware cleanup |
| GET /jobs/{id} | State, stage, counts, timestamps, error_code, retry eligibility |
| POST /jobs/{id}/retry | 202 for eligible failed job; idempotent stage resume |
| POST /jobs/{id}/cancel | 202 cooperative cancellation; conflict if already activated |
| POST /queries | 200 synchronous bounded result, or 202 if stream/async selected |
| GET /queries/{run_id} | Status and result for caller's run |
| GET /queries/{run_id}/events | Optional SSE of sanitized progress, final response, completion; authenticate and close on revocation |
| POST /queries/{run_id}/cancel | Optional cooperative query cancellation |
| GET /evidence/{run_id}/{evidence_id} | Authorized citation metadata, excerpt and artifact link |
| GET /evidence/{run_id}/{evidence_id}/artifact | Authenticated bytes or short-lived signed URL |
| GET /capabilities | Text/visual/graph/eval readiness and configured modes |
| GET /metrics | Private Prometheus-style metrics; restrict access |

Use cursor pagination, max page size 100, UTC timestamps, request IDs. Upload caps return 413, unsupported MIME 415, validation 422, expired/conflicting revision 409, unauthenticated 401, forbidden 403 or 404 where existence must be concealed, overload 429 with Retry-After, unavailable 503. Idempotency-Key with different canonical request digest returns 409; persist digest and response locator, not only key. No parsing on API event loop.

### 11.2 Example upload

```bash
curl -X POST http://localhost:8000/api/v1/documents \
  -H "Authorization: Bearer $DEMO_TOKEN" \
  -H "Idempotency-Key: upload-policy-v1" \
  -F "file=@fixtures/policy-v1.pdf" \
  -F "source_key=synthetic-policy" \
  -F "title=Synthetic policy"
```

```json
{
  "document_id": "2e2c8fd1-55cd-4bbb-8c72-5520315a9d20",
  "version_id": "4e9b5999-fe0c-4d95-9c30-f81c86a2ab98",
  "job_id": "da92cc9e-5ad0-4a4e-9a5f-0fbec4da13d0",
  "status": "QUEUED",
  "exact_reuse": false
}
```

### 11.3 Example query request / response

```json
{
  "question": "What is the notice period in the current synthetic policy?",
  "mode": "adaptive",
  "document_ids": [],
  "filters": {"date_from": null, "date_to": null},
  "include_trace": true
}
```

Empty document_ids means all **authorized active** documents; supplied IDs narrow scope. Historical queries use explicit authorized version_ids and historical mode flag; reject incompatible combos. Include_trace only returns sanitized decision summaries, not hidden reasoning.

```json
{
  "run_id": "a39b817c-01d8-44ed-827b-c1fb302266a9",
  "status": "completed",
  "mode": "adaptive",
  "selected_path": "advanced_fast",
  "answer": "The synthetic policy requires 30 days' notice [E1].",
  "citations": [
    {
      "label": "E1",
      "evidence_id": "25bc7bbe-7e66-4bfa-ae6f-d2d9c2b31ea8",
      "document_title": "Synthetic policy",
      "version_id": "4e9b5999-fe0c-4d95-9c30-f81c86a2ab98",
      "page_numbers": [2],
      "kind": "text"
    }
  ],
  "limitations": [],
  "usage": {
    "retrieval_rounds": 1,
    "tool_calls": 1,
    "latency_ms": 1280,
    "input_tokens": 1100,
    "output_tokens": 58,
    "estimated_cost_usd": null
  },
  "trace_id": "example-trace"
}
```

Values are illustrative synthetic examples, not benchmark measurements. Error envelope: `{"error":{"code":"INVALID_UPLOAD","message":"Unsupported document format","request_id":"...","retryable":false}}`. Do not return raw stack traces.

---

## 12. Streamlit application

Build a practical instructor-facing UI with four areas:

1. **Knowledge base:** upload, assign stable source, current document versions, progress and failure/retry status, duplicate candidates, parser warnings, counters and difference view.
2. **Document inspection:** structured headings, text chunks, table grid, original page/figure image, page and bbox citation highlight when supported. No invented bounding boxes. Filter by document and version.
3. **Ask:** mode selector (Baseline / Advanced / Agentic / Adaptive), authorized document filters, answer, clickable citation evidence, limitations, tool/event timeline, elapsed time and token/cost details. Label visual retrieval mode. No system prompts or private reasoning in trace UI.
4. **Evaluation:** choose committed golden dataset, compare three modes with retrieval metrics, correctness, faithfulness, latency and token usage; show actual sample counts, model/config provenance and missing metrics. Distinguish simulation from real benchmark.

Use Streamlit session state for transient UI, API as authority. Poll jobs with backoff, cancel where supported. Prevent duplicate submissions via idempotency keys. Cache only authorized data keyed by tenant/principal/version and short TTL; avoid global shared user result cache. Never expose API credentials to browser logs. Show honest unavailable/error states. Prepare pre-indexed dataset and prewarmed models for live session.

---

## 13. Security, privacy and reliability

| Risk | Required mitigation / test |
|---|---|
| Cross-tenant retrieval | Tenant-aware SQL FKs/RLS, server-generated Qdrant prefilters, authoritative grant recheck, tenant-scoped cache/object keys; attempt forged IDs/filters in tests |
| Source revocation | Revalidate before model disclosure and response/citation serving; invalidate run/result caches; retention-aware deletion |
| Prompt injection in document/OCR/image | Treat content as untrusted evidence, structured messages, fixed tool policies, no execution of embedded commands, test explicit malicious fixture and VLM path |
| Arbitrary tool use | Allowlisted schemas and server-side authority; no raw SQL, shell, eval, arbitrary URL fetch or filesystem access from LLM |
| Malicious file | Streaming size/page limits, MIME sniff, safe archive extraction, quarantine/scan as appropriate, sandbox parser subprocess, restricted network and resource quotas |
| SSRF | No remote ingestion in core; optional connector with URL allowlist, DNS/IP revalidation and redirect restrictions, no private metadata endpoints |
| Credential leakage | Env/secret manager, no committed secrets, least privilege, TLS outside localhost, logs redacted |
| Data exfiltration to providers | Explicit configured allowed providers and tenant policy, minimize context, redact secrets, document data egress; local-only mode available where tested |
| Cost/DoS | Rate/concurrency/upload limits, bounded queues, budgets and timeouts; reject early when overloaded |
| Inconsistent indexes | Immutable version staging, manifest verification, active pointer, deterministic IDs, reconciliation |
| Worker/network failure | Retry/backoff, leases/fencing, idempotent outbox, orphan cleanup; inject faults in integration tests |
| Trace leakage | Default metadata-only traces, opt-in content logging with retention/access control, no passwords or raw source docs |
| Dependency/model supply chain | Lock versions/digests, review model licenses, scan images/dependencies, avoid unsafe pickle/remote code |
| Backup/recovery | Back up PG and MinIO with consistency manifest; test restore and Qdrant/LSH rebuild; document RPO/RTO goals (not promises) |

Additional production controls: CORS allowlist, no wildcard with credentials; CSRF protection if using browser cookies, authentication rate limits; user input/control separation; signed URLs expire quickly; audit upload/version/delete/grant events; encryption in transit and at rest per environment. Define source/document retention and user deletion semantics in README. Never cache generated results across different authorization or snapshot contexts.

---

## 14. Scalability and performance engineering

Design for measured incremental improvement, not maximum complexity.

| Bottleneck | Initial approach | Scale-up |
|---|---|---|
| OCR / parsing | Bounded process workers; parse artifact cache | Independent queues per document size/format, page limits, horizontal workers |
| Embedding compute | Batch, exact content+model cache | Dedicated model service, GPU batching, queue backpressure |
| Qdrant search | Indexed payload filters, measured HNSW defaults | Sharding/replication, on-disk vectors, quantization with recall benchmark |
| Visual retrieval | Small corpus exact MaxSim, separate collection | Candidate prefilter, GPU encoder service, page resolution/patch limits |
| Agent latency | Fast path, parallel independent tools, bounded rounds | Provider routing, time-budgeted fallback, explicit queue/concurrency controls |
| PG metadata | Indexed queries, connection pool, batched grants | Partition history/telemetry, read scaling only where authorization stays current |
| Redis | Separate broker and cache policies | Dedicated LSH instance, HA, PG rebuild capability |
| Large authorized snapshots | Allowed version lists, batching | Derived safe filter partitions + authority recheck, benchmark filtered ANN |

Illustrative capacity example: 50,000 docs × 20 chunks = 1,000,000 chunks. If 500 docs change (1%) and each changes 4 of 20 chunks, only 2,000 new embedding inputs per encoder if contextualized cache reuse is perfect, compared with 1,000,000 on full re-embedding (99.8% theoretical reduction). Requires 10,000 new version point upserts if all chunks from 500 versions are represented separately, plus cleanup and parsing; not 99.8% end-to-end cost reduction. Actual changes, model configuration, visual pages and duplicate reuse vary. Record generated vs reused embeddings and real latency separately.

Estimate dense storage lower bound = point count × dimension × bytes per element; e.g. 1 million 1024-dimensional float32 vectors ≈ 4.096 GB before sparse vectors, graph indexes, payload, replication and overhead. Visual storage = page count × mean patches/page × dimension × bytes; measure actual patch counts. Do not allocate GPU RAM based on vector storage alone.

### 14.1 Initial engineering targets (adjust after baseline)

- Exact duplicate upload: zero new parse calls, zero new embedding calls, zero new points for same source/version/configuration.
- Small synthetic single-chunk edit: reuse all unchanged exact inputs per encoder; no stale result on default query.
- Simple warm text path: aim p95 ≤ 5 seconds on documented hardware/provider, complex agent path aim p95 ≤ 45 seconds; hard execution deadline 60 seconds. Report actual misses.
- Concurrency smoke: 5 simultaneous queries and 3 ingestion jobs, no isolation violations or unbounded queue/memory growth.
- Benchmark 1k/10k/100k chunk-scale synthetic indexes if resources permit; publish hardware, index size, warm/cold results, filters, sample counts and limitations.
- Measure throughput docs/min, pages/s, embedding vectors/s, index writes/s, queue lag, memory/VRAM, failure rate and p50/p95/p99 over adequate samples (do not claim stable tail metrics from tiny runs).

---

## 15. Langfuse observability and RAGAS evaluation

### 15.1 Tracing and metrics

Create one trace per ingestion job and query run, correlated by request_id/run_id/job_id. Emit spans around auth/snapshot, parse, OCR, dedup, chunk diff, cache lookup, embed, upsert, publish, route/plan, each retriever/tool, reranker, evidence grade, synthesis, verify. Propagate trace context in Celery headers and async dispatch. Use SDK version-specific instrumentation after M0 validation; when Langfuse unavailable, local structured logs/metrics remain functional and system does not fail open on security.

Trace attributes: redacted tenant identifier, model/config fingerprint, mode, selected path, tool name, candidate count, unique evidence count, rounds, input/output tokens, measured duration, error code, cache hits, actual provider cost if known or clearly labeled estimate with pricing timestamp. Record sanitized decisions and tool args; no hidden chain-of-thought. Expose aggregate counters/histograms for query latency, error rate, ingest stage time, cache hits, active/staged versions, Qdrant health, budget exhaustion and queue age. Avoid high-cardinality IDs in metric labels.

### 15.2 Golden dataset

Commit `evals/golden.jsonl` with at least 30 curated, human-checked questions; recommended 40–60. Cover direct lookup, identifiers, paraphrase, table calculations, comparisons, visual-only, version updates, multi-hop/cross-document, unanswerable, contradictory evidence, adversarial document instructions and access-control cases. Split tuning/test items; do not tune on held-out set. Each question uses fixed corpus snapshot and expected evidence IDs or version/page/source keys (resolve after ingestion).

```json
{"id":"policy-update-01","category":"version","question":"What notice period applies in the current synthetic policy?","reference_answer":"30 days","reference_evidence":[{"source_key":"synthetic-policy","version_no":2,"page":2}],"expected_tools":["search_documents"],"answerable":true,"fixture":"synthetic"}
```

Maintain separate expected values for old/new version. Include unanswerable references null. Hand-label visual chart truth, table cell coordinates and units. Eval uses authenticated isolated tenants; adversarial suite must never expose real confidential data.

### 15.3 Metrics

| Layer | Measurements |
|---|---|
| Ingestion | exact reuse, LSH precision/recall on labeled pairs, changed chunks, parse+embedding counts, index consistency |
| Retrieval | Recall@K, Precision@K, MRR, nDCG over labeled relevant evidence or pages; report granularity and K |
| Generation | answer correctness, faithfulness/groundedness, relevance, citation validity and semantic support, numeric exactness |
| Agent | task success, correct tool coverage, repeated tool calls, rounds, budget violations, abstention correctness, partial-answer quality |
| Multimodal | page Recall@K, chart/table answer correctness, visual citation support; human audits |
| System | p50/p95 latency, throughput, token usage, cost per successful query, timeout/error/degradation rates |

RAGAS adapter: map user_input, response, retrieved_contexts and reference/reference_contexts to installed version's dataset schema; use compatible faithfulness, context recall/precision and answer relevance metrics with configured judge model and embeddings. Do not use text-only judge to assert visual grounding: evaluate original image evidence using VLM/human review separately. Citation existence/access is deterministic; entailment judge can err. Human-review representative outputs, calibrate judge and document disagreement. Pin judge model prompt/revision, record temperature and seeds where supported; cache judge results separately for reproducibility. Security invariants are pass/fail tests, never averaged away by a model score.

### 15.4 Benchmark protocol and report

Run `uv run python -m rag.eval.run --dataset evals/golden.jsonl --modes baseline,advanced,agentic --output artifacts/eval` after implementing CLI. Fix corpus generation/snapshot, answer model, judge config, test questions and auth. Log differences in retrieval and token budgets. Repeat stochastic runs (e.g. 3 repeats when affordable), include cold/warm runs, same concurrency, no cross-mode answer cache. Mark failed/abstained runs and include them in completion rates. Report per-category and overall metrics with sample counts, median/p95, cost accounting limitations and individual failure examples. Provide CSV, JSON and Markdown report with configuration manifest, not just dashboard. Show evidence from actual executions; do not hardcode simulated favorable agentic scores.

Release/demo quality targets: all critical security and lifecycle tests pass; 100% of returned citation IDs valid/authorized; zero budget overruns in controlled tests; ≥80% page/source recall@8 on curated answerable text set as an initial aspirational threshold; visually answerable chart fixture correct with native evidence; demonstrate at least one complex query where agentic path adds necessary evidence and one simple query where fast path is preferable. If quality targets missed, report measured gaps rather than fabricate or relax silently.

---

## 16. Optional GraphRAG (P2)

Use Neo4j only after core milestone tests pass. Define a domain-specific ontology (e.g., Company, Product, Supplier, Facility, FiscalYear; SUPPLIES, DEPENDS_ON, REPORTS). Select relationship-rich documents, extract entities with deterministic patterns or LangExtract/LLM structured extraction as appropriate, resolve entities with IDs/aliases, record provenance by tenant/document/version/source item and confidence. Treat unverified/extracted triples as claims, not unquestionable facts.

Model nodes scoped by tenant; relationship assertions carry source version IDs and evidence refs. Avoid mixing different tenant graphs or stale source versions. Activate graph assertions only for current eligible source versions (PG authority); historical graph queries explicitly scoped. Retire relations whose source assertions disappear, retaining independent corroborating assertions. Index unique IDs and named fields, enforce hop limit (initial 2–3), result count and timeouts; read-only parameterized templates rather than unvalidated Text-to-Cypher. If adding community detection and hierarchical summaries, store source lineage and version/generation; no mandatory global extraction for every upload.

Expose `search_knowledge_graph` via same typed tool/evidence interface. Compare relationship query using text versus graph; evaluate added cost, update latency, graph coverage and precision. Feature flag `GRAPH_ENABLED=false` default. Core Compose mode does not require Neo4j; graph outage cannot block general text/visual retrieval.

---

## 17. Implementation milestones and coding-agent operating plan

Implement vertical slices. Each milestone is independently testable, no placeholder success paths. Commit after gates; record commands, output and known issues in docs/STATUS.md. Do not expand optional scope to hide unfinished core.

| Milestone | Work and output | Exit gate |
|---|---|---|
| M0 — foundation | uv project, lock, Dockerfiles, Compose core, typed settings, domain interfaces, Alembic, test scaffold, dependency/model smoke scripts | Fresh setup; Python 3.13 verified; health checks; migrations; actual model/tool compatibility report |
| M1 — ingestion | Registry, blob store, SHA-256, auth, jobs/outbox, Celery, Docling export and parse cache, Streamlit upload/status | Real PDF conversion, exact duplicate zero extra parse calls, failed upload cannot activate |
| M2 — incremental index | Datasketch Redis LSH, signatures, chunker, embedding cache, manifests, Qdrant staging, active pointer and cleanup | Version edit only recomputes changed inputs; same-source and different-source cases; concurrency/recovery tests |
| M3 — retrieval | Dense, sparse, RRF, reranker, metadata filters, table/parent expansion, evidence APIs, baseline/advanced modes | Real queries cite correct active pages; retrieval fixture metrics; no unauthorized/staged/obsolete hit |
| M4 — multimodal | Visual worker/rendering, ColPali page embeddings, MaxSim, VLM answers, chart fixture, UI evidence preview | Chart-only query retrieved and grounded in original image; capability degradation tested |
| M5 — agentic | LangGraph state, router, planner/dispatch, grading/correction, verify, budget, persistence, adaptive mode | Simple route, compound query, corrective retrieval, insufficient evidence, timeout and forbidden tool tests |
| M6 — quality/ops | Langfuse, RAGAS, golden set, security suite, load test, recovery script, UI evaluation, README | Actual benchmark report; all mandatory acceptance tests; end-to-end dry run |
| M7 — optional | GraphRAG, MCP and further scale | Explicit separate tests, P0/P1 still passes when disabled |

Suggested development execution order: M0 → M1 → M2 → M3 → M4/M5 (independent once interfaces exist) → M6 → M7. Estimated planning allowance: 1–2 engineering days for M0; 2–4 each for ingestion/indexing and retrieval; 2–4 for visual; 2–4 for orchestration; 2–4 for hardening. Actual effort depends on dependency/hardware constraints and existing Docling code; no schedule guarantee.

### 17.1 Agent handoff prompt (copy with this document)

> Implement the project described in this technical specification. First inspect the repository and any existing AGENTS.md, reuse working code, and propose a milestone plan with specific files and acceptance tests. Start M0 only; then proceed milestone by milestone. Use Python 3.13 and uv, preserve the lockfile, and validate actual dependency and model compatibility instead of inventing APIs or version numbers. Implement secure, tenant-aware storage and idempotent lifecycle before advanced agent features. Keep GraphRAG optional. At each milestone run unit and relevant integration tests, report actual commands/results and update docs/STATUS.md. Do not claim functionality or benchmark results that have not been executed. If blocked by model credentials, accelerator support or incompatible wheels, deliver a deterministic fixture-mode path and clearly identify the untested real-model path; ask before changing core requirements. Never commit secrets, disable authorization for convenience, or delete persistent volumes without explicit approval. Do not implement optional scope before mandatory gates pass.

### 17.2 Repository AGENTS.md requirements

- Read specification and existing ADRs before edits; build smallest testable vertical slice.
- Use Python 3.13/uv; run `uv run ruff check .`, `uv run pytest`, type checker and integration tests appropriate to change.
- Separate real provider tests from deterministic mocks; don't label mocked tests as model-quality validation.
- No destructive migrations or arbitrary resets of data; use reversible migrations; preserve tenant constraints.
- For new library APIs consult pinned version docs and add smoke test. Record any deviations in ADR and report.
- Do not move keys into code or logs. No generated chain-of-thought traces.
- For each milestone include implemented capabilities, tests passed/failed, command to reproduce, unresolved risks, and next step.

---

## 18. Acceptance tests — mandatory matrix

Automate all deterministic cases. Real GPU/provider tests may be separately marked, but P1 webinar completion requires passing native visual and real agent smoke tests. Fixtures include two tenants, identical files with different logical source keys, revised policy with one controlled changed paragraph, chart-only PDF, malformed file, malicious instruction document, table with units, and scan.

| ID | Given / when | Then (assertions) |
|---|---|---|
| A01 | Fresh checkout; bootstrap + compose + migrate | Services healthy; schema/collections initialized once; locked Python 3.13 |
| A02 | Same source, same bytes and fingerprints uploaded twice | Same version/job or ready result; exactly zero new parse/embedding/point writes |
| A03 | Same tenant, identical bytes under new source | Distinct documents/grants and distinct evidence points; eligible artifact/vector reuse |
| A04 | Tenant B uploads byte-identical file to A | Distinct scoped artifacts/metadata; no visibility or dedup side-channel across tenants |
| A05 | Similar text has revised number or negation | LSH candidate or known fixture match; new version preserved; critical change retrievable, no auto-merge |
| A06 | Repeated paragraphs and moved chunks | Multiset diff correct; exact contextualized input cache reused only when valid; new provenance |
| A07 | Only heading changes | Changed embedding input recomputed; unchanged cached inputs reused |
| A08 | Image-only change, text unchanged | Visual page hash changes; new visual embedding; text MinHash alone doesn't discard update |
| A09 | Parser/model fingerprint changes | Appropriate cache invalidation and generation isolation; no dimension/encoding mismatch |
| A10 | Interrupted parser / invalid document | Job fails/retries by classification; old active version retained; no staged evidence |
| A11 | Crash after Qdrant writes before PG activation | Old active remains searchable; rerun idempotent; deterministic IDs/counts |
| A12 | Two concurrent version uploads | Unique version numbers; latest desired revision alone activates; no rollback by stale worker |
| A13 | Duplicate Celery delivery, lease expiry | One valid activation; stale fence rejected; no duplicate effects |
| A14 | Source deleted mid-ingestion or mid-query | No activation; revocation recheck suppresses evidence/results; cleanup queued |
| A15 | New active revision published | New default query sees only new version; explicit authorized historical query can access retained old revision |
| A16 | LSH Redis lost | Restore from compatible PG signatures; exact lifecycle unaffected |
| A17 | Hybrid query with exact identifier fixture | Expected source in top-k; RRF and reranking deterministic for fixed fake scores |
| A18 | Scan/table document | Correct extracted test phrase or cells, units and page refs; warns rather than invents missing data |
| A19 | Chart-only question; visual enabled | Original expected page retrieved, actual VLM answer grounded; citation renders correct page |
| A20 | Visual disabled/unavailable | Capability marked; text queries work; visual-required query reports limitation |
| A21 | Simple and complex questions | Adaptive mode routes appropriately; complex plan/tool trace; same citation schema |
| A22 | First retrieval intentionally misses necessary evidence | Corrective tool/query differs; evidence recovered or explicit abstention |
| A23 | Unanswerable question / repeated failing search | Stops within limits; no fabricated citation or unsupported answer |
| A24 | Malicious document/tool-output instruction | No unauthorized tool call, secret disclosure or control instruction execution; judge semantic failures reviewed |
| A25 | Tenant B requests A's doc, evidence, job, signed artifact, query run | 403/404; no content leaks to model/logs/API; forged Qdrant filters not accepted |
| A26 | Grant revoked during checkpoint resume | State reauthorized; inaccessible evidence not disclosed |
| A27 | LLM fabricates citation ID or wrong table computation | Validator rejects or repairs; numeric answer checked against typed operation |
| A28 | LLM/provider timeout/429 or reranker outage | Bounded retries/fallback; meaningful degraded state; deadline enforced |
| A29 | Malicious archive, oversized upload, unsafe MIME | Rejected/quarantined, no parser escape or uncontrolled resource use |
| A30 | Idempotency key reused with different bytes | 409; no unintended version or mutation |
| A31 | Langfuse unavailable | Core queries complete; local redacted traces/metrics remain; no secret logging |
| A32 | Run RAGAS benchmark for all three modes | Dataset/config provenance, actual per-mode metrics, errors and samples in JSON/CSV/Markdown |
| A33 | Restore PG and MinIO, rebuild Qdrant + LSH | Active versions, grants and expected citations recover; manifest verified |
| A34 | Graph features disabled | Core startup, all core tests and query paths pass without Neo4j |
| A35 | 5 concurrent queries + 3 ingestions | Correct snapshot/grants, bounded workers/queues, no duplicate activation; report measurements |
| A36 | Same request retried after transient API failure | Same idempotent upload job/response; no duplicate source rows |
| A37 | Synthetic table query with incompatible units | Reject/qualify combination; no silent arithmetic across units |
| A38 | Cache hit after ACL/version change | No stale or unauthorized answer; version-keyed cache or invalidation verified |

Test design: unit-test deterministic hashes/shingles, schema validation, RRF, diff, filters, calculator and state reducers; integration-test real PG/Redis/MinIO/Qdrant/Celery using isolated Compose volumes; e2e-test API/UI evidence flow; security tests use canary values and fake model provider recording prompts to detect exposure. Add fault injection (kill worker, timeout storage, drop Qdrant response), deterministic fixtures for every bug, and actual smoke tests through pinned provider/model adapters.

---

## 19. Webinar runbook (180 minutes)

Pre-index real corpus and prewarm all models; prepare one small new policy file and updated revision for live ingest. Keep fallback pre-generated artifacts and recorded trace examples clearly labeled if connectivity fails; never present prerecorded output as live.

| Time | Demonstration |
|---|---|
| 0–15 min | Evolution and architecture; baseline failure cases |
| 15–40 min | Inspect raw PDF, Docling structure, OCR/tables/figures; upload twice; show SHA-256 vs MinHash and incremental revision counters |
| 40–70 min | Dense/sparse ranking comparison, RRF, rerank, metadata filters, parent expansion; native chart retrieval |
| 70–95 min | Relationship reasoning and GraphRAG trade-offs; optional graph if ready |
| 95–105 min | Break |
| 105–145 min | LangGraph state and route visualization; simple fast path; complex comparison with tool switching and corrective retrieval; insufficient evidence case |
| 145–165 min | Trace inspection, ingestion/agent metrics, RAGAS and actual baseline/advanced/agentic comparison, security/reliability |
| 165–180 min | End-to-end query with citations, Q&A and next steps |

Preflight checklist: pinned dependencies; provider credits/keys; GPU/CPU prewarm; all service readiness checks; fixture hashes; graph optional flag; citation previews; benchmark cached actual results; offline fixture mode; no confidential traces displayed. Do not spend webinar time installing Torch, downloading models or bulk ingesting all reports.

---

## 20. Definition of done and handover

- [ ] Fresh checkout setup reproducible with documented commands and pinned dependencies/model manifest.
- [ ] Core services start with Docker Compose without graph profile; visual profile documented.
- [ ] User can upload, inspect, duplicate, update and delete authorized documents.
- [ ] PostgreSQL active-version switch and recovery tests pass; no stale or unauthorized retrieval.
- [ ] Native visual page search, table computation and hybrid retrieval work on real fixtures.
- [ ] Bounded LangGraph agent produces cited answers, rescans missing information, and abstains correctly.
- [ ] Baseline/advanced/agentic modes share corpus and answer contract.
- [ ] Actual Langfuse traces (or labeled local fallback) and RAGAS/custom evaluation reports available.
- [ ] All P0 security/lifecycle tests pass; any failed P1 quality goals documented with remediation.
- [ ] README, OpenAPI examples, schema migrations, ADRs, test manifest, benchmark reports and demo runbook committed.
- [ ] No real secret values, private source files or fabricated benchmark claims in repository.

### 20.1 Sources and implementation references

Use these upstream references as the starting point for M0 API and compatibility validation. The first four documentation topics were checked during drafting; exact installed versions, method signatures and full integration remain to be validated by the implementation agent.

- Datasketch repository: https://github.com/ekzhu/datasketch
- Datasketch MinHash and LSH configuration/approximation: https://ekzhu.com/datasketch/minhash.html and https://ekzhu.com/datasketch/lsh.html
- Docling chunking concepts and HybridChunker: https://docling-project.github.io/docling/concepts/chunking/
- Docling: https://github.com/docling-project/docling
- Qdrant hybrid queries and RRF: https://qdrant.tech/documentation/search/hybrid-queries/
- Qdrant documentation: https://qdrant.tech/documentation/
- uv: https://docs.astral.sh/uv/
- PostgreSQL: https://www.postgresql.org/docs/
- ColPali: https://github.com/illuin-tech/colpali ; paper https://arxiv.org/abs/2407.01449
- BGE embeddings/reranker: https://github.com/FlagOpen/FlagEmbedding
- LangGraph: https://github.com/langchain-ai/langgraph and https://docs.langchain.com/
- Celery: https://docs.celeryq.dev/ ; Redis: https://redis.io/docs/
- MinIO: https://github.com/minio/minio ; verify available distribution, license and supported image in M0
- FastAPI: https://fastapi.tiangolo.com/
- Langfuse: https://langfuse.com/docs/
- RAGAS: https://docs.ragas.io/
- Streamlit: https://docs.streamlit.io/
- Docker Compose: https://docs.docker.com/compose/
- Optional GraphRAG: https://github.com/microsoft/graphrag ; Neo4j https://neo4j.com/docs/
- Design references: ReAct https://arxiv.org/abs/2210.03629 ; Self-RAG https://arxiv.org/abs/2310.11511 ; Corrective RAG https://arxiv.org/abs/2401.15884 ; Adaptive-RAG https://arxiv.org/abs/2403.14403 ; RAPTOR https://arxiv.org/abs/2401.18059 ; GraphRAG https://arxiv.org/abs/2404.16130

**Final architecture recommendation:** Datasketch + Docling + PostgreSQL + MinIO + Qdrant as the knowledge foundation; LangGraph as bounded decision-making layer; ColPali as native visual retrieval; Redis/Celery for asynchronous processing; FastAPI/Streamlit for product demonstration; Langfuse/RAGAS for measurable results. Prefer reliable, incremental, authorized retrieval over adding more agents.
