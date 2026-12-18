# 3 · Retrieval architecture

```mermaid
flowchart LR
    Q[Query + mode] --> R[Resolve authorized snapshot from PostgreSQL]
    R --> S[Version refs + snapshot_id recorded on query_run_versions]
    S --> D[Dense query: BGE-M3 adapter → top 30 named 'dense' points]
    S --> P[Sparse query: BM25/M3 lexical → top 30 named 'sparse' points]
    D --> F[Local RRF fusion k=60, deterministic tie-break by point ID]
    P --> F
    F --> RR[Cross-encoder rerank → top 8; timeout/error → fused fallback flagged degraded]
    RR --> PE[Parent-section expansion for top chunks, bounded token budget]
    PE --> CTX[Evidence contracts → agent / answer]
    CTX --> RE[Re-authorize versions: grants + lifecycle active + snapshot membership]
```

## Snapshots and authorization (the non-negotiable part)

1. `RetrievalService.resolve_snapshot` queries PostgreSQL for documents readable by the principal (explicit `document_grants`, deny-by-default), active lifecycle, and either the current `active_version_id` or explicitly requested retained historical version IDs (READY/SUPERSEDED). The result is a `Snapshot` of `VersionRef`s + a `snapshot_id`, stored in `query_runs.snapshot_id` and `query_run_versions`.
2. Every Qdrant filter is built only by trusted code via `build_qdrant_filter`: `tenant_id` match + `version_id` MatchAny(allowed IDs) + optional `document_id` match + `publication_ts` range. Empty snapshot → empty results, never an unfiltered search. The agent cannot supply tenant IDs, ACLs, or filter objects.
3. **Before evidence leaves retrieval** every retriever calls `_revalidate`, which re-checks `authorize_version_ids` (current grant + document not deleted) and snapshot membership. Staged/queued revisions are invisible because they are not active version IDs in PG; revocation/deletion fails closed even mid-run (verified by tests).

## Retrieval primitives

- **Dense** (`search_dense`): query encoder → `dense` named vector → top 30. Scores are cosine similarities; not probabilities.
- **Sparse** (`search_sparse`): lexical weights with matching intake vocabulary; top 30 preserving numbers/identifiers.
- **Hybrid** (`hybrid_search`): both branches with identical filters, fused locally with **reciprocal rank fusion** (`score = Σ 1/(k + rank)`, k=60, one-based ranks, missing = 0, deterministic tie-break by point ID). Raw cosine and sparse scores are never added. Qdrant returns only IDs/scores; text and provenance are fetched from PostgreSQL chunk rows.
- **Rerank** (`rerank_evidence`): batch scoring of query against title + section path + chunk text; returns top-k with updated rank/score; any timeout/error falls back to fused order and sets `degraded_rerank=true` (surfaced as a limitation in the answer).
- **Parent expansion**: top chunks receive their same-section sibling context from the same immutable version, bounded by `PARENT_MAX_TOKENS` and the global context token budget, preserving provenance. Section headers are stripped before extractive sentence selection.
- **Metadata search**: typed SQL filters over authorized documents (title contains, MIME type, publication date range, document IDs) — never generated SQL.
- **Structured table query** (`query_structured_data`): loads the immutable table artifact JSON (grid + cells + units + captions), validates column/row selectors, parses numeric cells with currency/unit prefix/suffix, rejects incompatible units (e.g., `kWh` vs `kJ`), and computes with Python `Decimal` (`extract`, `sum`, `average`, `min`, `max`, `count`, `difference`, `percent_change`, including cross-column difference/percent change). Rejects missing/non-numeric values instead of guessing.
- **Version compare** (`compare_document_versions`): authorized diff of chunks/pages between two snapshot versions.
- **Visual retrieval** (`visual_search`): page images are rendered during ingestion, embedded into `rag_visual_g1` as ColPali-style multivectors (`page` named vector, MaxSim comparator). Query uses the same checkpoint's query encoder; top 3–5 authorized page evidences include artifact keys. If `VISUAL_ENABLED=false` or the backend fails, retrieval raises a typed `VISUAL_DISABLED`/unavailable error and the agent records an explicit limitation instead of fabricating a chart interpretation. (Fixture visual embeddings validate plumbing only; real ColPali is a heavy GPU/remote-model path.)

## Canonical evidence contract

`rag/domain/models.py::Evidence` is the only shape crossing retrieval → agent → API:
`evidence_id` (stable within a version; chunk UUID), `tenant_id`, `document_id`, `version_id`, `kind` (`text|table|figure|visual_page|metadata|graph`), `title`, `page_numbers` (one-based original pages, empty if unavailable), `section_path`, `source_item_refs`, `bbox[]` (page + origin + units + page dimensions, normalized at UI boundary), `text`, `artifact_id`, `retrieval_tool`, `rank`, `score`, `source_uri` (sanitized display URI). Unknown pages/coords stay empty — never invented. Scores from different retrievers are not comparable; fused/reranked scores stay within their branch.

## Context engineering

Evidence is merged by `evidence_id` (dedupe), budgeted (~6,000 text tokens default), ordered strongest-source-first, and keeps conflicting versions/values distinct. Structured tool outputs carry a typed computation record alongside the evidence ID so numeric claims can be verified against the exact operation, not just lexical overlap.

## Tested behaviours

Hybrid determinism and exact identifier retrieval; metadata/date/section filters; parent expansion; structured difference `$2.5 million` + incompatible-unit rejection; reranker outage fallback flag; staged version invisibility; revocation fail-closed (dense search returns `[]`, verification marks claims unsupported); visual retrieval with an injected deterministic encoder/VLM and explicit degradation when disabled.
