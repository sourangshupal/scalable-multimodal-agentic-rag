# 4 · Agentic RAG orchestration (LangGraph)

```mermaid
flowchart TD
    START([START]) --> INIT[initialize: auth, snapshot, budgets, run row]
    INIT --> ROUTE{route}
    ROUTE -- simple --> FAST[fast_path: baseline dense OR advanced hybrid+rerank]
    ROUTE -- complex --> PLAN[plan: ≤4 typed subquestions]
    ROUTE -- unsupported --> ABSTAIN[abstain]
    FAST --> GRADE[grade evidence per subquestion]
    PLAN --> DISPATCH[dispatch allowlisted tools concurrently]
    DISPATCH --> MERGE[merge/dedupe evidence]
    MERGE --> GRADE
    GRADE -- sufficient --> SYNTH[synthesize claims + citations]
    GRADE -- missing, budget left --> CORRECT[correct: new tool/query or typed table math]
    CORRECT -- tasks --> DISPATCH
    CORRECT -- none --> ABSTAIN
    SYNTH --> VERIFY[verify claims: IDs, auth, numbers, entailment]
    VERIFY -- all supported --> FINALIZE[finalize: recheck auth/deadline, render citations]
    VERIFY -- unsupported, repair 0 --> REPAIR[repair: drop unsupported claims once]
    REPAIR --> VERIFY
    VERIFY -- unresolved --> ABSTAIN
    ABSTAIN --> END([END])
    FINALIZE --> END
```

## State contract & reducers

`rag/agents/state.py::AgentState` (TypedDict) holds: `run_id`, `question`, `snapshot_id`, `mode`, `route`, `selected_path`, `plan: list[SubQuestion]`, `pending_tasks: list[ToolTask]`, `evidence: Annotated[list[Evidence], merge_evidence_by_id]` (dedupe by ID, keep expanded text), `subquestion_evidence`, `tool_results` (including structured computation records), `grades: dict[str, EvidenceGrade]`, `retrieval_round`, `max_retrieval_rounds`, `steps`, `tool_calls`, `token_usage`, `errors: Annotated[list[ToolError], append_errors]`, `attempted_signatures`, `draft: AnswerDraft`, `verification: VerificationResult`, `repair_count`, `limitations`, `status`, `final_answer`, `citations`. Server-side `AuthContext`/`Runtime`/retrieval service live in the LangGraph runtime context, never in user/LLM-supplied state; credentials and images are not serialized into checkpoints.

## Routing and planning

- **Unsupported guard applies in every mode**: obvious prompt-injection/jailbreak/tool-abuse requests abstain (`insufficient_evidence`) even for `baseline`/`advanced`.
- **Modes**: `baseline` → dense top-k fixed path; `advanced` → advanced fast path; `adaptive` → heuristics (with LLM structured-output fallback when a real LLM backend is configured) classify `simple` vs `complex`; `agentic` → always graph loop.
- **Complexity signals**: comparisons/years, calculations, visual terms, version references, compound clauses.
- **Planning**: deterministic decomposition (max 4 subquestions, DAG validation, tool allowlist) or LLM structured JSON plan with validation and safe fallback; malformed plans fall back to a single safe subquestion.
- **Tasks**: visual subquestions map to `search_visual_content` when visual is enabled (otherwise text fallback + explicit limitation); metadata questions map to `search_document_metadata`; default `search_documents` (hybrid+rerank+parent expansion).

## Tool allowlist (typed Pydantic args, server-derived scope)

| Tool | Args (validated) | Notes |
|---|---|---|
| `search_documents` | `query`, `mode: dense|hybrid`, `limit`, `document_ids?`, dates?, `section?` | Scope defaults from server request; unknown/extra fields (e.g., forged tenant IDs) are ignored; snapshot filters always enforced |
| `search_visual_content` | `query`, `limit ≤10`, filters | Requires visual enabled; typed `unavailable` otherwise |
| `search_document_metadata` | title/mime/date/document filters | Authorized document metadata only |
| `retrieve_parent_section` | `evidence_id`, `max_tokens` | Must be in snapshot & re-authorized |
| `query_structured_data` | `table_evidence_id`/`table_ref`, selectors, row filters, `operation`, columns | Typed `Decimal` computation; rejects incompatible units/missing values/out-of-scope refs |
| `compare_document_versions` | `document_id`, `version_a`, `version_b` | Both versions must be in the authorized snapshot (explicit historical policy) |
| `calculate` | `operation` (add/subtract/multiply/divide), `operands`, `unit?` | Decimal parsing only; rejects code/non-numeric; no `eval` |
| `search_knowledge_graph` | entity/relation filters | Disabled capability in this build → typed `unavailable` |

Tool failures are typed (`unavailable`, `timeout`, `invalid_input`, `forbidden`, `insufficient_evidence`, `transient`) with externally concealed existence for forbidden resources; raw connection errors are never exposed.

## Concurrency, budgets, deadlines

`dispatch` runs tasks under an async semaphore (`MAX_CONCURRENT_TOOLS=3`) with per-tool timeouts and asynchronous `to_thread` execution; independent subquestions run in parallel. `RunBudget` atomically reserves retrieval rounds (default 3), tool calls (10), agent steps (12), and enforces a wall deadline (60s) across every node, including verification/repair. All exit paths (timeout, missing modality, budget exhaustion) mark explicit limitations/status; a single unavailable modality cannot fail an unrelated text question.

## Grading, correction and typed computation

- **Grade**: deterministic lexical relevance (requires question keywords *and* any numeric tokens to appear in the evidence context; typed-tool evidence is trusted) or an LLM structured grader when configured; returns supported/missing/contradictory with evidence IDs and `missing_fact`.
- **Corrective loop**: missing subquestions get a materially different candidate (simplified dense query, tool switch, original-question fallback, missing-fact query) whose canonical signature was not already attempted. Comparison/percentage/“how much more” questions trigger a deterministic `numeric_table_task`: it inspects the retrieved table artifact, infers row filters and year/column operands, and calls `query_structured_data` for `difference`/`percent_change`/`sum`/`average` — no LLM arithmetic required.
- **Synthesis**: real LLM backend → structured claims JSON `{claims:[{text, evidence_ids}]}`; fixture mode → extractive sentence selection (IDF-weighted, numeric-intent aware, section headers stripped), table lookup answers (`Director: Approval Limit = $10,000`), typed computation claims, and VLM answers for visual pages (fixture VLM truthfully says it cannot interpret images).
- **Verification**: deterministic checks first — cited evidence IDs exist in this run, are currently authorized and in the snapshot, every number in a claim appears in cited evidence or a typed computation record; visualization-only claims are marked supported-with-human-review note; then optional LLM entailment (advisory). One repair pass drops unsupported claims; if none remain → explicit abstention. Citations are rendered server-side as `E1, E2…` mapped to evidence IDs, version, pages and kind.

## Persistence & traces

`run_agent_query` persists the result, usage and all collected evidence references in `query_runs`/`query_evidence`; `run_agent_query(checkpointer=...)` accepts a LangGraph checkpointer (not wired to the API by default). Traces are sanitized decision summaries only — route, plan, grades status, tool names, rounds, errors, limitations — **no hidden chain-of-thought, prompts, or secrets**. Langfuse export is optional; local redacted spans always exist and Langfuse outages never fail a query.
