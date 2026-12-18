# 1 · RAG philosophy & design principles

## The problem with naive RAG

A typical "naive RAG" pipeline is: embed chunks → cosine top-k → stuff into a prompt → ask an LLM. It fails in predictable ways that the golden dataset deliberately covers:

| Failure | What happens | What this project does instead |
|---|---|---|
| Exact-value lookups | Similar-looking paragraphs outrank the exact identifier | Dense **and** sparse retrieval fused by RRF, then cross-encoder reranking |
| Unit/currency mistakes | LLM guesses arithmetic over prose | Typed table retrieval + `Decimal` computation record, verified against evidence |
| Version drift | Old policy text mixed with new text | PostgreSQL active pointer + immutable versions + snapshot-scoped retrieval |
| Stale/unauthorized content | Post-filtering leaks evidence to prompts | Authorized version IDs are resolved **before** searching and re-checked before disclosure |
| Conflicting evidence | Silently picks one value | Contradictions retained; insufficient-evidence status when unsupported |
| Unanswerable questions | Model invents an answer | Explicit `insufficient_evidence` abstention with no citations |
| Visual charts | Captions can't answer what only the image shows | Native page-image retrieval (ColPali-style multivectors) + VLM answer path |
| Prompt injection in documents | Model follows instructions inside a PDF | Content is untrusted data, tools are a fixed allowlist, user/control separation |
| Repeated ingestion cost | Re-parse and re-embed unchanged content | SHA-256 exact reuse, parse-artifact cache, embedding cache keyed by exact input+model fingerprint |
| Silent degradation | A broken reranker/visual path fails mysteriously | Explicit degraded flags/limitations, never fabricated confidence |

## Three comparable modes (same corpus, same answer contract)

- **Baseline** — dense top-k → answer. Fast, single retriever, no rerank, no agency.
- **Advanced** — hybrid (dense+sparse fused with RRF) → rerank → parent-section context → answer.
- **Agentic** — complexity-aware router: simple questions take the advanced fast path; complex questions get a typed plan, parallel tool dispatch, evidence grading, corrective retrieval, typed table math, synthesis and claim verification.
- **Adaptive** (default) — deterministic fast path for simple questions, graph loop for complex ones; the selected path is recorded in the response and trace.

Mode differences are **configuration/path choices in one codebase**, not three forks. The evaluation runner forces each mode on the same snapshot, model backends, and citation contract so the comparison is meaningful.

## Architectural invariants

1. **PostgreSQL is authoritative.** Identities, grants, active/desired version pointers, job state, manifests and query runs live in PG. Qdrant/Redis are derived and rebuildable.
2. **Immutable artifacts.** Raw bytes, Docling JSON, rendered pages, table JSON, figures and cached vectors are immutable objects under server-generated tenant-scoped keys.
3. **No half-indexed revision becomes visible.** A revised version is parsed, chunked, embedded, upserted and verified while staged; visibility flips only through a fenced PostgreSQL pointer swap.
4. **Staging ≠ activation.** Qdrant queries always carry an explicit authorized version-ID filter derived from PostgreSQL.
5. **Version-scoped points.** Every version gets distinct point IDs even when vectors are reused, so provenance is exact and deleting one version cannot delete another's evidence.
6. **Transactional outbox + fenced workers.** Celery is at-least-once; workers claim leases with monotonic fencing tokens; stale workers cannot publish.
7. **Evidence leaves retrieval only after re-authorization.** Grants and deletion are rechecked before evidence enters a model prompt and again before emitting citations/artifacts.
8. **Citations are typed, server-rendered evidence IDs.** The model never invents URLs or page numbers; claim → evidence IDs → validated.
9. **Untrusted data.** Document text, OCR, images and tool outputs are data, never instructions. Tools are a fixed allowlist; no SQL/shell/eval/URL-fetch.
10. **Honest degradation.** Missing reranker, disabled visual path, missing VLM or fixture backends produce explicit limitations/flags, never fabricated results.

## Fixture backends vs real models

The repository ships deterministic **fixture** encoders/reranker/LLM/VLM so tests, the offline demo, and CI are reproducible without downloading multi-GB checkpoints. They are clearly labeled and fingerprinted (`fixture-*-vN`). Real adapters (FlagEmbedding BGE-M3, FastEmbed BM25, BGE reranker, ColPali, OpenAI-compatible LLM/VLM, Langfuse, RAGAS) sit behind the same ports and are selected via environment variables. **Never present fixture scores as semantic model-quality benchmarks**; see `docs/STATUS.md` for what was and wasn't validated.
