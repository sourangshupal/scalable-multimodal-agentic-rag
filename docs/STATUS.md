# Implementation status

Updated: 2026-12-17 · Environment: macOS arm64, Python 3.13.18 (uv), Docker 29.10 / Compose v5.8, local Compose infra on 127.0.0.1.

This file records what was **actually implemented and executed**, with honest gaps. Fixture model backends are deterministic offline stand-ins — results from them are simulation, not semantic quality claims.

## Milestones

| Milestone | Status | Notes |
|---|---|---|
| M0 foundation | Done | uv project + lock, `.python-version`=3.13, Dockerfiles, Compose core with pinned digests (Postgres 17, Qdrant v1.20.4, Redis 8.12, Bitnami-legacy MinIO 2025.5.24, optional Neo4j), typed Pydantic settings + deterministic fingerprints, domain contracts/ports, Alembic migration (19 tables + tenant-composite FKs), test scaffold, `make models` smoke report (`python -m rag.scripts.models_smoke`). |
| M1 ingestion | Done | Streaming upload validation (MIME/magic/zip-bomb/PDF page caps), SHA-256 exact reuse, transaction + outbox job admission, Celery worker + dispatcher, Docling PDF/DOCX/PPTX/HTML parsing with parse-artifact cache, immutable artifact keys, OCR scan fixture, Streamlit upload/status. |
| M2 incremental index | Done | Datasketch MinHash (affine32, persisted raw hashvalues + scheme fingerprint), Redis LSH namespaced per tenant/scheme with PG rebuild fallback, Docling HybridChunker (deterministic fallback backend), UUIDv5 chunk/point IDs, multiset diff, verified embedding cache, staged Qdrant upserts, manifest/point-count verification, fenced atomic activation, reconciliation/retention purge, LSH rebuild support. |
| M3 retrieval | Done | Auth-scoped Qdrant snapshot filters, dense/sparse/local RRF hybrid, cross-encoder adapter + deterministic fallback, parent section expansion, metadata/date/title search, structured table queries (Decimal, units, incompatible-unit rejection), version compare, evidence APIs, baseline/advanced modes. |
| M4 multimodal | Partial (fixture-validated) | Visual page rendering/upload, visual collection multivectors/MaxSim, visual worker profile, VLM adapter boundary, chart fixture, capability degradation. Pipeline verified end-to-end with injected deterministic visual encoder + fake VLM; **real ColPali checkpoint and real VLM were not downloaded/tested** (adapter written against installed `colpali-engine` API; marked `real_model`). |
| M5 agentic | Done (fixture-validated) | LangGraph StateGraph with explicit TypedDict state/reducers, initialize/route/plan/dispatch (async semaphore + per-tool timeouts)/merge/grade/correct/synthesize/verify/repair/finalize/abstain, RunBudget+deadline, typed tool allowlist, deterministic corrective structured-table computation for compare/difference/percent-change, extractive+LLM synthesis paths, citation verification/repair, sanitized trace. Durable persistence via `query_runs`/`query_evidence`; optional LangGraph PostgreSQL checkpointer is supported by `run_agent_query(checkpointer=...)` but not wired into the API process. |
| M6 quality/ops | Done (fixture-validated) | Local span tracer + optional Langfuse adapter (outage-safe), redacting structlog JSON logs, Prometheus-style metrics endpoint, Prometheus-style registry, golden dataset (36 items across all required categories, tuning/test split), evaluation runner with Recall@8/Precision@8/MRR/nDCG, correctness, citation validity, lexical support proxy, latency/token/error summaries → JSON/CSV/Markdown with provenance; guarded RAGAS adapter (skipped in fixture mode); security/e2e/unit/integration suites; reconcile script; docs. |
| M7 optional | Not implemented | Graph tool is registered only as a disabled capability (returns typed `unavailable` unless enabled and configured; Neo4j compose profile placeholder); MCP tools, web connectors, multi-agent teams, user memory, distributed deployment not built (per brief, P2 after mandatory gates). |

## Executed verification (actual commands)

- `uv run pytest tests -q` → **27 passed** (14 unit + 5 ingestion/lifecycle + 3 retrieval/agent/visual + 2 API e2e + 3 security) in ~195s against real local Compose infrastructure.
- `uv run ruff check .` → All checks passed. `uv run mypy src` → Success: no issues found in 78 source files.
- `uv run python -m rag.scripts.seed` → 10 synthetic fixtures ingested and activated (policy v1→v2 on same logical source, financials, battery table, FAQ, DOCX handbook, PPTX deck, malicious HTML, chart-only, OCR scan).
- `uv run python -m rag.eval.run --dataset evals/golden.jsonl --modes baseline,advanced,agentic --output artifacts/eval` (fixture-mode simulation, 36 items, 1 repeat):
  - baseline: 27/36 correct (0.750), Recall@8 0.948, MRR 0.902, nDCG@8 0.912, p95 42ms
  - advanced: 29/36 correct (0.806), Recall@8 0.966, MRR 0.966, nDCG@8 0.966, p95 49ms
  - agentic: 35/36 correct (0.972), Recall@8 0.931, MRR 0.966, nDCG@8 0.939, p95 71ms
  - citation validity 1.0, error rate 0.0, forbidden-string hits 0 in all modes; only agentic miss is `visual-01` (needs a real VLM). Reports in `artifacts/eval/` (JSON/CSV/MD with dataset hash, fingerprints and backends).
- `uv run python -m rag.scripts.demo` → live scripted queries (adaptive fast path, agentic structured computation `$2.5 million`, unanswerable abstention, prompt-injection refusal, historical version query).
- `uv run python -m rag.scripts.models_smoke --prewarm` → docling/tokenizer/langgraph/qdrant/datasketch imports OK; infra connectivity reported.
- OCR scan through Docling rapidocr ~34s cold, cached afterwards.
- Docker: `docker compose config -q` OK; `docker build -f docker/api.Dockerfile -t rag-api-check .` succeeded (~8 min with PyTorch deps); tagging the image and running `docker compose up -d --no-build migrate api` produced migrate exit 0 and `/health/live` 200, `/health/ready` 200 (all core checks ok), `/openapi.json` 200. Worker/UI images were not built in this session; full `compose up --build` not exercised end-to-end.

Note: `completion_rate` in the report counts completed/partial/degraded; explicit abstentions (`insufficient_evidence`, including the five unanswerable items) are scored separately by correctness/abstention and remain in denominators.

## Unresolved risks and gaps

- Real model adapters (`FlagEmbedding`, `fastembed`, `ColPali`, OpenAI-compatible LLM/VLM) are implemented behind ports but **not validated against live checkpoints/endpoints**; real-model smoke tests are not run in this offline environment. No model downloads on live API requests — use `make models`. Added HTTP adapters `OpenAICompatibleDenseEncoder` (`POST /embeddings`) and `OpenAICompatibleReranker` (`POST /rerank`) for OpenRouter-style endpoints (e.g. `qwen/qwen3-embedding-8b`, `qwen/qwen3-reranker-8b`), covered by mock-transport unit tests; they are still unvalidated against live OpenRouter in this session.
- Row-level security and least-privilege runtime DB role enforcement at query level are not enabled (compose creates `rag_app`/`rag_migrator` roles and default grants; application-layer tenant checks + composite FKs + cross-tenant tests are in place).
- MinIO official Docker Hub image was removed; `bitnamilegacy/minio@sha256:451f…` is pinned for local demo (ADR 0004).
- Neo4j/GraphRAG, MCP tools, connectors, multi-agent, persistent user memory, distributed deployment are out of scope for this pass.
- Worker/dispatcher/UI Docker images were not built and full `compose up --build` was not run end-to-end; `migrate` and `api` containers were smoke-tested from the built API image. Dispatcher/outbox flow and worker pipeline were exercised in tests/manual smoke (direct worker invocation and faked-sender outbox test), not via a live Celery broker round-trip in this session.
- Dependency warning: Docling emits deprecation/`force_full_page_ocr` warnings; monitored pin in `uv.lock`.
- `hyphen/negation` near-duplicate tuning relies on MinHash banding; short revisions can have ~60% candidate recall at threshold 0.85 (A05 explicitly allows "LSH candidate or known fixture match"). Longer documents behave better; threshold is configurable.

## Next steps

1. Run `make models` with real backends configured and mark real-model smoke tests (`-m real_model`) for dense/sparse/rerank/ColPali/VLM/LLM endpoints on target GPU/CPU.
2. Validate `docker compose up` on a clean host + wire optional Postgres checkpointer and RLS/transaction tenant context.
3. Optionally implement M7 GraphRAG behind `GRAPH_ENABLED`.
