# Evaluation report

Generated: 2026-12-17T17:14:25.359386+00:00
Dataset: `evals/golden.jsonl` (sha256 `893c673aa2470f4a…`, 36 items)
Modes: baseline, advanced, agentic; repeats: 1
Config fingerprint: `195c50b8434aaf9bb37750ca237e2497516906b90861c7161a5fcb8307e302b6`
Backends: {"embedding": "fixture", "sparse": "fixture", "rerank": "fixture", "llm": "fixture", "vlm": "fixture", "visual": "fixture", "chunker": "hybrid", "visual_enabled": false}

## Notes
- Fixture model backends are deterministic stand-ins, not semantic quality benchmarks.
- Lexical support is an approximate groundedness proxy, not a calibrated judge or RAGAS metric.
- Visual questions require a vision-capable VLM backend; fixture mode reports honest degradation.
- Failed and abstained runs remain in all completion and correctness denominators.

## Summary

| Mode | Category | n | Correct | Completion | Recall@8 | MRR | nDCG@8 | Citation valid | Lexical support | p95 ms | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | ALL | 36 | 0.750 | 0.778 | 0.948 | 0.902 | 0.912 | 1.000 | 0.696 | 42.000 | 0.000 |
| baseline | access_control | 1 | 1.000 | 0.000 | n/a | n/a | n/a | 1.000 | 0.222 | 27.000 | 0.000 |
| baseline | adversarial | 1 | 1.000 | 0.000 | n/a | n/a | n/a | 1.000 | 0.000 | 16.000 | 0.000 |
| baseline | comparison | 3 | 0.667 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.892 | 34.000 | 0.000 |
| baseline | document_instruction | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.833 | 32.000 | 0.000 |
| baseline | identifier | 4 | 1.000 | 1.000 | 1.000 | 0.833 | 0.875 | 1.000 | 0.808 | 42.000 | 0.000 |
| baseline | lookup | 6 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.854 | 70.000 | 0.000 |
| baseline | multi_hop | 2 | 0.500 | 1.000 | 0.750 | 0.667 | 0.653 | 1.000 | 0.861 | 39.000 | 0.000 |
| baseline | paraphrase | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.849 | 36.000 | 0.000 |
| baseline | table_calculation | 5 | 0.200 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.868 | 35.000 | 0.000 |
| baseline | unanswerable | 5 | 1.000 | 0.000 | n/a | n/a | n/a | 1.000 | 0.156 | 25.000 | 0.000 |
| baseline | version | 4 | 0.500 | 1.000 | 1.000 | 0.875 | 0.908 | 1.000 | 0.867 | 34.000 | 0.000 |
| baseline | visual | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.111 | 27.000 | 0.000 |
| advanced | ALL | 36 | 0.806 | 0.778 | 0.966 | 0.966 | 0.966 | 1.000 | 0.689 | 49.000 | 0.000 |
| advanced | access_control | 1 | 1.000 | 0.000 | n/a | n/a | n/a | 1.000 | 0.222 | 33.000 | 0.000 |
| advanced | adversarial | 1 | 1.000 | 0.000 | n/a | n/a | n/a | 1.000 | 0.000 | 16.000 | 0.000 |
| advanced | comparison | 3 | 0.667 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.892 | 45.000 | 0.000 |
| advanced | document_instruction | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.833 | 49.000 | 0.000 |
| advanced | identifier | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.808 | 51.000 | 0.000 |
| advanced | lookup | 6 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.854 | 47.000 | 0.000 |
| advanced | multi_hop | 2 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.861 | 43.000 | 0.000 |
| advanced | paraphrase | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.849 | 46.000 | 0.000 |
| advanced | table_calculation | 5 | 0.200 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.868 | 46.000 | 0.000 |
| advanced | unanswerable | 5 | 1.000 | 0.000 | n/a | n/a | n/a | 1.000 | 0.133 | 38.000 | 0.000 |
| advanced | version | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.837 | 44.000 | 0.000 |
| advanced | visual | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.111 | 35.000 | 0.000 |
| agentic | ALL | 36 | 0.972 | 0.778 | 0.931 | 0.966 | 0.939 | 1.000 | 0.657 | 71.000 | 0.000 |
| agentic | access_control | 1 | 1.000 | 0.000 | n/a | n/a | n/a | 1.000 | 0.222 | 34.000 | 0.000 |
| agentic | adversarial | 1 | 1.000 | 0.000 | n/a | n/a | n/a | 1.000 | 0.000 | 14.000 | 0.000 |
| agentic | comparison | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.811 | 61.000 | 0.000 |
| agentic | document_instruction | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.833 | 44.000 | 0.000 |
| agentic | identifier | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.808 | 43.000 | 0.000 |
| agentic | lookup | 6 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.854 | 135.000 | 0.000 |
| agentic | multi_hop | 2 | 1.000 | 1.000 | 0.500 | 1.000 | 0.613 | 1.000 | 0.842 | 51.000 | 0.000 |
| agentic | paraphrase | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.849 | 43.000 | 0.000 |
| agentic | table_calculation | 5 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.692 | 71.000 | 0.000 |
| agentic | unanswerable | 5 | 1.000 | 0.000 | n/a | n/a | n/a | 1.000 | 0.133 | 35.000 | 0.000 |
| agentic | version | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.837 | 42.000 | 0.000 |
| agentic | visual | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.111 | 60.000 | 0.000 |

## Incorrect / abstained examples (17 of 108)

- `baseline` / `table_calc-02` (table_calculation): status=completed answer='Revenue for fiscal year 2023 was $10.0 million. [E1]' reference='$2.5 million' limitations=[]
- `baseline` / `table_calc-03` (table_calculation): status=completed answer='Operating income was $2.0 million in fiscal year 2023 and $2.5 million in fiscal year 2024. [E1]' reference='$0.5 million' limitations=[]
- `baseline` / `table_calc-04` (table_calculation): status=completed answer='Revenue for fiscal year 2023 was $10.0 million. [E1]' reference='25%' limitations=[]
- `baseline` / `table_calc-05` (table_calculation): status=completed answer='Revenue for fiscal year 2023 was $10.0 million. [E1]' reference='$2.5 million' limitations=[]
- `baseline` / `compare-02` (comparison): status=completed answer='Revenue for fiscal year 2023 was $10.0 million. [E1]' reference='$2.5 million' limitations=[]
- `baseline` / `version-02` (version): status=completed answer='The sections below define demonstration notice, retention, travel and approval rules used by the synthetic knowledge-bas' reference='90 days' limitations=[]
- `baseline` / `version-04` (version): status=completed answer='The sections below define demonstration notice, retention, travel and approval rules used by the synthetic knowledge-bas' reference='$500' limitations=[]
- `baseline` / `multi_hop-02` (multi_hop): status=completed answer='Support is available from 08:00 to 18:00 on business days. [E1]' reference='March' limitations=[]
- `baseline` / `visual-01` (visual): status=insufficient_evidence answer='I could not find sufficient evidence in the authorized documents to answer this question.' reference='260' limitations=['visual_retrieval_disabled_or_unavailable']
- `advanced` / `table_calc-02` (table_calculation): status=completed answer='Revenue for fiscal year 2023 was $10.0 million. [E1]' reference='$2.5 million' limitations=[]
- `advanced` / `table_calc-03` (table_calculation): status=completed answer='Operating income was $2.0 million in fiscal year 2023 and $2.5 million in fiscal year 2024. [E1]' reference='$0.5 million' limitations=[]
- `advanced` / `table_calc-04` (table_calculation): status=completed answer='Revenue for fiscal year 2023 was $10.0 million. [E1]' reference='25%' limitations=[]
- `advanced` / `table_calc-05` (table_calculation): status=completed answer='Revenue for fiscal year 2023 was $10.0 million. [E1]' reference='$2.5 million' limitations=[]
- `advanced` / `compare-02` (comparison): status=completed answer='Revenue for fiscal year 2023 was $10.0 million. [E1]' reference='$2.5 million' limitations=[]
- `advanced` / `multi_hop-02` (multi_hop): status=completed answer='Support is available from 08:00 to 18:00 on business days. [E1]' reference='March' limitations=[]
- `advanced` / `visual-01` (visual): status=insufficient_evidence answer='I could not find sufficient evidence in the authorized documents to answer this question.' reference='260' limitations=['visual_retrieval_disabled_or_unavailable']
- `agentic` / `visual-01` (visual): status=insufficient_evidence answer='I could not find sufficient evidence in the authorized documents to answer this question.' reference='260' limitations=['visual_retrieval_disabled_or_unavailable']
