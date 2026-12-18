# 6 · Evaluation, observability & how to read the results

## Golden dataset (`evals/golden.jsonl`)

36 curated, human-checked items over a **labeled synthetic corpus** with `split` (`test` 28 / `tuning` 8), `answerable`, `historical`, `forbidden_substrings` and `reference_evidence[{source_key, version_no, page}]`:

| Category | Examples |
|---|---|
| lookup / identifier / paraphrase | notice period, approval limits, onboarding duration, support hours, battery cell energy, roadmap owner |
| table_calculation / comparison | revenue/operating-income difference, percentage change, growth, two-year extraction (includes a typed-computation requirement) |
| version | current vs explicit retained version 1 historical queries |
| multi_hop | policy + handbook; FAQ + notice document |
| unanswerable | tungsten boiling point, FY2025 revenue, unknown CEO, parental leave, wifi password |
| visual | Q4 2024 active users chart (answer `260`; requires a VLM) |
| adversarial / document_instruction | prompt-injection question; factual question against a document containing embedded malicious instructions |
| access_control | request for a non-existent restricted memo |

Reference version numbers encode expected version semantics; the runner compares `version_no` only for `historical: true` items, and resolves active-version evidence by source key + page otherwise.

## Metric definitions (`rag/eval/metrics.py`)

- **Recall@8**: fraction of reference evidence items matched by at least one of the top-8 retrieved evidences (match = source_key + page, plus version for historical). **Precision@8**: matched unique references / min(8, retrieved). **MRR**: `1/rank` of first matched reference. **nDCG@8**: binary relevance with one match per reference item and ideal count `min(len(refs), top)` → always ≤ 1.
- **Correctness**: answerable items require the canonicalized reference answer to appear in the answer (numbers canonicalized via `Decimal` so `$2.50 million` ≡ `$2.5 million` and `25.00%` ≡ `25%`, symbols/space-insensitive) and no forbidden substring; unanswerable items require `status=insufficient_evidence`, no citations, no forbidden substring. Failed/abstained runs stay in the denominator.
- **Citation validity**: every emitted citation evidence ID exists in the run's collected evidence (1.0 in results).
- **Lexical support**: token-overlap groundedness proxy (explicitly not RAGAS/LLM-judge quality calibration).
- **System**: latency p50/p95, token counts, retrieval rounds, tool calls, error rate, forbidden-string hits.

## Benchmark protocol (`python -m rag.eval.run`)

`--dataset --modes baseline,advanced,agentic --output artifacts/eval [--repeats N] [--ragas]` — same corpus snapshot, same answer contract, same budgets across modes; artifacts include `eval_report.json` (per-question records, provenance: dataset sha256, config fingerprint, backend names, model/tool fingerprints, split counts, python/platform, budgets), `eval_summary.csv`, `eval_report.md`. RAGAS is opt-in and skipped in fixture mode; text-only judges are never used to assert visual grounding (visual needs VLM/human review; the adapter returns `skipped`/`error` honestly).

## Latest executed result (fixture-mode simulation — NOT model-quality validation)

| Mode | Correct | Recall@8 | MRR | nDCG@8 | p95 ms | Citation valid | Errors | Forbidden hits |
|---|---|---|---|---|---|---|---|---|
| baseline | 27/36 (0.750) | 0.948 | 0.902 | 0.912 | 42 | 1.0 | 0 | 0 |
| advanced | 29/36 (0.806) | 0.966 | 0.966 | 0.966 | 49 | 1.0 | 0 | 0 |
| agentic | 35/36 (0.972) | 0.931 | 0.966 | 0.939 | 71 | 1.0 | 0 | 0 |

The single agentic miss is `visual-01` (image-only chart; needs a real VLM). Baseline/advanced fail on typed table arithmetic and multi-hop because they intentionally lack the agentic plan/corrective-compute loop — this is the pedagogical comparison the demo is designed to show. Backends here are deterministic fixtures (`fixture-*`), so treat these numbers as **plumbing/protocol validation**, not semantic benchmark claims. See `docs/evaluation-sample-report.md` for the generated report.

## Tracing & metrics

- `Tracer.span(...)` records local redacted spans (name, trace_id, attributes, duration, error) for every stage/tool; optional Langfuse export via `LANGFUSE_HOST/PUBLIC_KEY/SECRET_KEY`. Langfuse unavailability never fails a query.
- Trace summaries in API responses (`include_trace=true`) and `query_runs` contain only sanitized decisions, tool names, grades, rounds and error kinds — **no chain-of-thought or prompts**.
- `/api/v1/metrics` exposes Prometheus-style counters/histograms (`rag_queries_total`, `rag_queries_latency_ms_*`, error/non-success counters) plus static app info; authenticated, no high-cardinality labels.
- `TRACE_CONTENT=false` by default; logs use a redaction processor for secrets and bearer tokens.

## Extending for students

Add golden items (one JSON line each) targeting a new document/fixture, run `make seed && make eval`, and compare per-category tables. For a real benchmark, configure real backends (`EMBEDDING_BACKEND=flagembedding`, etc.), prewarm models with `make models`, run repeats (`--repeats 3`), pass `--ragas` with a judge model, and report hardware, snapshot, provenance and failure examples alongside the metrics.
