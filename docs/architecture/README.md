# 📚 Project documentation & architecture guide

This folder is the teaching companion to the codebase. It explains **why** each layer exists, how data moves through the system, what the trust boundaries are, and where the deliberate trade-offs and known gaps are.

## Reading order

| # | Document | What you learn |
|---|---|---|
| 1 | [RAG philosophy & design principles](01-rag-philosophy.md) | Why naive RAG breaks, how baseline → advanced → agentic differ, the invariants the whole codebase is built around. |
| 2 | [Ingestion architecture](02-ingestion-architecture.md) | Upload → validation → Docling → parse artifacts → MinHash/LSH → chunking → diff/cache → Qdrant staging → fenced activation. |
| 3 | [Retrieval architecture](03-retrieval-architecture.md) | Snapshots & authorization, dense/sparse/RRF hybrid, rerank, parent expansion, structured tables, visual MaxSim. |
| 4 | [Agentic RAG orchestration](04-agentic-orchestration.md) | LangGraph state graph, routing/planning, typed tools, budgets, grading, corrective retrieval, verification, citations, abstention. |
| 5 | [Data model, lifecycle & security](05-data-model-and-lifecycle.md) | PostgreSQL authority, immutable object keys, outbox/fencing, tenant isolation, untrusted-data rules, gaps. |
| 6 | [Evaluation, observability & results](06-evaluation-and-observability.md) | Golden dataset, metric definitions, benchmark protocol, tracing/Langfuse, how to read the fixture-mode numbers honestly. |
| — | [ADRs](ADRs/) | Point-in-time decisions (monolith+fixture backends, object keys, outbox/fencing, MinIO image substitution, security posture). |
| — | [STATUS](STATUS.md) | What was executed, exact test/eval results, unresolved risks. |
| — | [Runbook](runbook.md) · [API examples](api-examples.md) · [Sample eval report](evaluation-sample-report.md) | Live demo flow, curl walkthroughs, generated benchmark report. |

## One-paragraph mental model

**PostgreSQL is the source of truth** for who exists (tenants/principals), what documents/versions are active, who may read them, and what jobs are running. **MinIO holds immutable bytes and derived artifacts** under server-generated tenant-scoped keys. **Qdrant and Redis are derived indexes** that can be rebuilt from PostgreSQL + object storage. **Ingestion never mutates an active version**; it stages a fully verified revision and flips the PostgreSQL pointer in one fenced transaction. **Retrieval resolves an authorized snapshot of active (or retained historical) version IDs first**, applies those exact IDs as Qdrant prefilters, and re-checks grants/deletion before any text or image crosses the model boundary. **The agent is a bounded decision layer** on top of the same retrieval primitives: it routes simple questions to a deterministic fast path, plans complex ones, calls only typed allowlisted tools, computes arithmetic with `Decimal` (never `eval`), verifies claims against evidence IDs and typed computation records, and abstains when evidence is missing.

## Classroom path (90 minutes)

1. **15 min — Why RAG fails.** Show `evals/golden.jsonl` categories (lookup, table calculation, multi-hop, version, unanswerable, adversarial). Compare baseline vs advanced vs agentic from `docs/evaluation-sample-report.md`.
2. **25 min — Ingestion & incremental reuse.** Trace `POST /documents` → `admit_upload` → outbox → worker `run_ingestion_job`. Upload `policy-v1.pdf`, then the same bytes again (200 `exact_reuse`), then `policy-v2.pdf` (diff: 4 unchanged chunks reused, 1 changed chunk recomputed, new active version, old retained for historical query).
3. **20 min — Retrieval internals.** Run dense vs sparse vs hybrid on an identifier query; show RRF fusion formula `Σ 1/(60+rank)`; show reranker fallback flag; show table `difference`/`percent_change` via typed `query_structured_data`.
4. **20 min — Agent graph.** Ask a simple question (`selected_path=advanced_fast`) vs a compound one (`selected_path=agentic`); inspect the sanitized trace; demonstrate the corrective round that calls `query_structured_data`, the unanswerable abstention, and the prompt-injection refusal.
5. **10 min — Trust boundaries & gaps.** Tenant isolation tests, revocation fail-closed, untrusted document content, fixture-vs-real backend boundary, RLS/checkpointer gaps.

## Student exercises

- Add a new fixture document type and a golden question; re-run `make eval` and explain the metric changes.
- Break authorization on purpose (remove a grant mid-query) and trace where the pipeline fails closed.
- Lower/raise `MINHASH_THRESHOLD` and measure near-duplicate candidate recall/precision on labeled fixture pairs.
- Replace the fixture dense encoder with a real local BGE-M3 (or remote embeddings) adapter and compare retrieval metrics on the same corpus.

## Diagrams

All diagrams in these docs use Mermaid and render in GitHub, GitLab, Obsidian, and most Markdown viewers.
