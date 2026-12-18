# Demo / webinar runbook (condensed)

## Preflight (do before the session)

1. `make infra` (or `make up` with images built) and wait for healthy services; `make migrate-local`.
2. `make models` — verify Python 3.13/uv, Docling/tokenizer imports, libs, and connectivity checks; prewarm Docling layout/OCR models (first scan conversion is slower).
3. `make seed` — pre-index the clearly labeled synthetic corpus; confirm all 10 fixtures `activated`. Keep `policy-v2.pdf` available for a live revision upload if desired.
4. `make eval` — pre-generate `artifacts/eval/` (fixture-mode simulation; label it honestly on slides).
5. Run `make demo` once; optionally pre-start API (`make up`) and Streamlit UI.
6. If offline connectivity fails, clearly label pre-generated artifacts as recorded; never present them as live. Never show confidential traces or real secrets.

## Suggested 180-minute flow

- 0–15: Evolution and architecture; baseline failure cases (single dense chunk, no citations/abstention).
- 15–40: Inspect raw PDF → Docling structure/chunks/tables; upload twice showing SHA-256 exact reuse (zero new parse/embed); logical-source copy reuse; upload revised policy showing near-duplicate candidate, diff (unchanged/added/removed), reused embeddings, new active version and old historical citations.
- 40–70: Dense vs sparse vs hybrid/RRF/rerank, metadata filters, parent expansion; structured table calculation with typed verification (difference/percent change); native chart page retrieval (requires `VISUAL_ENABLED=true` + ColPali + VLM backend; in offline fixture mode show honest degraded limitation and the injected-test proof).
- 70–95: Relationship reasoning and GraphRAG trade-offs (optional graph profile is a placeholder; disabled by default).
- 95–105: Break.
- 105–145: LangGraph route visualization: adaptive simple fast path vs complex agentic plan/parallel tool dispatch/corrective structured computation/verification; insufficient-evidence abstention; prompt-injection refusal.
- 145–165: Sanitized traces (`include_trace=true`, `GET /metrics`), evaluation report comparison (baseline/advanced/agentic with sample counts, provenance and limitations), security/reliability notes.
- 165–180: End-to-end question with citations + evidence inspection, Q&A, next steps (real model validation, RLS/checkpointer hardening, GraphRAG).

## Commands used in the demo

```bash
make seed                       # or scripts: python -m rag.scripts.seed
make demo                       # scripted queries + version/duplicate/eval summaries
make eval                       # artifacts/eval/{eval_report.json, eval_summary.csv, eval_report.md}
make reconcile                  # requeue expired leases, cancel stale staged, purge expired versions/runs
```

`make demo` prints: three-mode answers with citations, structured table calculation, historical version query, unanswerable abstention, prompt-injection refusal, and points to the latest evaluation report. In fixture mode visual questions report the explicit `visual_retrieval_disabled_or_unavailable` / `visual_answer_requires_a_vision_capable_provider_backend` limitation rather than inventing numbers.
