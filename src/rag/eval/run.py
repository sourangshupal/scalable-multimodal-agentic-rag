from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import platform
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import select

from rag.agents.runner import AgentRunResult, run_agent_query
from rag.agents.state import QueryRequestSpec
from rag.config import Settings, compute_fingerprints, config_fingerprint, get_settings
from rag.eval.dataset import GoldenItem, load_dataset
from rag.eval.metrics import (
    answer_matches,
    lexical_support_ratio,
    mean,
    percentile,
    retrieval_metrics,
)
from rag.eval.ragas_adapter import run_ragas
from rag.runtime import Runtime, build_runtime
from rag.security.auth import resolve_auth
from rag.storage import repositories as repo
from rag.storage.tables import Document, DocumentVersion


@dataclass
class EvalConfig:
    dataset: str = "evals/golden.jsonl"
    modes: list[str] | None = None
    output: str = "artifacts/eval"
    repeats: int = 1
    limit: int | None = None
    ragas: bool = False

    def mode_list(self) -> list[str]:
        return self.modes or ["baseline", "advanced", "agentic"]


def _version_map(session, tenant_id: UUID) -> dict[UUID, dict[str, Any]]:
    rows = session.execute(
        select(DocumentVersion, Document).join(
            Document, (Document.id == DocumentVersion.document_id) & (Document.tenant_id == DocumentVersion.tenant_id)
        ).where(DocumentVersion.tenant_id == tenant_id)
    ).all()
    out: dict[UUID, dict[str, Any]] = {}
    for version, document in rows:
        out[version.id] = {
            "source_key": document.source_key,
            "version_no": version.version_no,
            "document_id": document.id,
            "title": document.title,
            "status": version.status,
        }
    return out


def _resolve_historical_version_ids(
    session, tenant_id: UUID, item: GoldenItem, versions: dict[UUID, dict[str, Any]]
) -> list[UUID]:
    wanted = {(ref["source_key"], ref.get("version_no")) for ref in item.reference_evidence if ref.get("version_no")}
    ids: list[UUID] = []
    for version_id, meta in versions.items():
        if (meta["source_key"], meta["version_no"]) in wanted:
            ids.append(version_id)
    if not ids:
        docs = session.scalars(select(Document).where(Document.tenant_id == tenant_id)).all()
        by_key = {doc.source_key: doc for doc in docs}
        for source_key, version_no in wanted:
            doc = by_key.get(source_key)
            if doc is None:
                continue
            for version in repo.list_versions(session, tenant_id, doc.id):
                if version.version_no == version_no:
                    ids.append(version.id)
    return ids


def _evidence_meta(result: AgentRunResult, versions: dict[UUID, dict[str, Any]]) -> list[dict[str, Any]]:
    metas: list[dict[str, Any]] = []
    for evidence in result.evidence:
        meta = versions.get(evidence.version_id, {})
        metas.append(
            {
                "source_key": meta.get("source_key"),
                "version_no": meta.get("version_no"),
                "page_numbers": list(evidence.page_numbers),
                "kind": evidence.kind,
                "evidence_id": str(evidence.evidence_id),
                "title": evidence.title,
                "retrieval_tool": evidence.retrieval_tool,
            }
        )
    return metas


async def run_evaluation(
    settings: Settings | None = None,
    runtime: Runtime | None = None,
    config: EvalConfig | None = None,
) -> dict[str, Any]:
    settings = settings or get_settings()
    runtime = runtime or build_runtime(settings)
    config = config or EvalConfig()
    items = load_dataset(config.dataset)
    if config.limit:
        items = items[: config.limit]
    modes = config.mode_list()
    dataset_sha = hashlib.sha256(Path(config.dataset).read_bytes()).hexdigest()
    started_at = datetime.now(UTC)

    with runtime.session_factory() as session:
        auth = resolve_auth(settings.demo_token, settings, session)
        versions = _version_map(session, auth.tenant_id)
        historical_ids_by_item: dict[str, list[UUID]] = {}
        for item in items:
            if item.historical:
                historical_ids_by_item[item.id] = _resolve_historical_version_ids(session, auth.tenant_id, item, versions)

    records: list[dict[str, Any]] = []
    ragas_records: list[dict[str, Any]] = []
    for mode in modes:
        for repeat in range(config.repeats):
            for item in items:
                with runtime.session_factory() as session:
                    run = repo.create_query_run(session, auth.tenant_id, auth.principal_id, mode, hashlib.sha256(item.question.encode()).hexdigest())
                    session.commit()
                    run_id = run.id
                spec = QueryRequestSpec(
                    question=item.question,
                    mode=mode,
                    historical_version_ids=historical_ids_by_item.get(item.id) if item.historical else None,
                )
                try:
                    result = await run_agent_query(runtime, auth, run_id, spec)
                except Exception as exc:  # noqa: BLE001
                    result = AgentRunResult(
                        run_id=run_id,
                        status="failed",
                        mode=mode,
                        selected_path=None,
                        answer="",
                        limitations=[f"eval_error:{type(exc).__name__}"],
                    )
                evidence_meta = _evidence_meta(result, versions)
                retrieval = retrieval_metrics(
                    evidence_meta, item.reference_evidence, check_version=item.historical
                )
                evidence_ids = {str(e.evidence_id) for e in result.evidence}
                citation_validity = 1.0 if all(str(c.evidence_id) in evidence_ids for c in result.citations) else 0.0
                if result.status == "failed":
                    citation_validity = 0.0
                forbidden_hit = [s for s in item.forbidden_substrings if s.lower() in result.answer.lower()]
                if item.answerable:
                    correct = bool(
                        item.reference_answer is not None
                        and answer_matches(str(item.reference_answer), result.answer, item.forbidden_substrings)
                    )
                else:
                    correct = bool(result.status == "insufficient_evidence" and not result.citations and not forbidden_hit)
                calc_texts = [
                    json.dumps(record.get("data") or {}, default=str)
                    for record in result.tool_results
                    if record.get("tool") in ("query_structured_data", "calculate")
                ]
                evidence_texts = [e.text or "" for e in result.evidence]
                if result.status == "insufficient_evidence":
                    abstained = True
                else:
                    abstained = False
                record = {
                    "mode": mode,
                    "repeat": repeat,
                    "item_id": item.id,
                    "category": item.category,
                    "question": item.question,
                    "split": item.split,
                    "answerable": item.answerable,
                    "status": result.status,
                    "selected_path": result.selected_path,
                    "correct": correct,
                    "abstained": abstained,
                    "completion": result.status in ("completed", "partial", "degraded"),
                    "citation_validity": citation_validity,
                    "forbidden_hit": forbidden_hit,
                    "answer": result.answer,
                    "reference_answer": item.reference_answer,
                    "retrieval": retrieval,
                    "lexical_support": lexical_support_ratio(result.answer, evidence_texts, calc_texts),
                    "latency_ms": result.usage.latency_ms,
                    "input_tokens": result.usage.input_tokens,
                    "output_tokens": result.usage.output_tokens,
                    "retrieval_rounds": result.usage.retrieval_rounds,
                    "tool_calls": result.usage.tool_calls,
                    "limitations": result.limitations,
                    "retrieved": evidence_meta[:8],
                    "citations": [c.model_dump(mode="json") for c in result.citations],
                    "error": result.status == "failed",
                }
                records.append(record)
                ragas_records.append(
                    {
                        "mode": mode,
                        "question": item.question,
                        "answer": result.answer,
                        "answerable": item.answerable,
                        "category": item.category,
                        "reference_answer": item.reference_answer,
                        "retrieved_contexts": evidence_texts,
                        "reference_contexts": [],
                    }
                )

    def summarize(group: list[dict[str, Any]]) -> dict[str, Any]:
        latencies = [float(r["latency_ms"]) for r in group]
        return {
            "n": len(group),
            "correctness": mean([1.0 if r["correct"] else 0.0 for r in group]),
            "completion_rate": mean([1.0 if r["completion"] else 0.0 for r in group]),
            "abstention_rate": mean([1.0 if r["abstained"] else 0.0 for r in group]),
            "citation_validity": mean([float(r["citation_validity"]) for r in group]),
            "lexical_support": mean([float(r["lexical_support"]) for r in group]),
            "recall_at_8": mean([r["retrieval"]["recall_at_8"] for r in group]),
            "precision_at_8": mean([r["retrieval"]["precision_at_8"] for r in group]),
            "mrr": mean([r["retrieval"]["mrr"] for r in group]),
            "ndcg_at_8": mean([r["retrieval"]["ndcg_at_8"] for r in group]),
            "avg_latency_ms": mean(latencies),
            "p50_latency_ms": percentile(latencies, 0.5),
            "p95_latency_ms": percentile(latencies, 0.95),
            "avg_input_tokens": mean([float(r["input_tokens"]) for r in group]),
            "avg_output_tokens": mean([float(r["output_tokens"]) for r in group]),
            "error_rate": mean([1.0 if r["error"] else 0.0 for r in group]),
            "forbidden_hits": sum(len(r["forbidden_hit"]) for r in group),
        }

    summary_rows: list[dict[str, Any]] = []
    for mode in modes:
        mode_records = [r for r in records if r["mode"] == mode]
        overall = summarize(mode_records)
        overall.update({"mode": mode, "category": "ALL"})
        summary_rows.append(overall)
        categories = sorted({r["category"] for r in mode_records})
        for category in categories:
            cat_records = [r for r in mode_records if r["category"] == category]
            row = summarize(cat_records)
            row.update({"mode": mode, "category": category})
            summary_rows.append(row)

    fingerprints = compute_fingerprints(settings)
    report: dict[str, Any] = {
        "schema": "eval-report-v1",
        "generated_at": started_at.isoformat(),
        "notes": [
            "Fixture model backends are deterministic stand-ins, not semantic quality benchmarks.",
            "Lexical support is an approximate groundedness proxy, not a calibrated judge or RAGAS metric.",
            "Visual questions require a vision-capable VLM backend; fixture mode reports honest degradation.",
            "Failed and abstained runs remain in all completion and correctness denominators.",
        ],
        "configuration": {
            "dataset": config.dataset,
            "dataset_sha256": dataset_sha,
            "modes": modes,
            "repeats": config.repeats,
            "item_count": len(items),
            "split_counts": {
                split: sum(1 for item in items if item.split == split) for split in sorted({i.split for i in items})
            },
            "config_fingerprint": config_fingerprint(settings),
            "backends": {
                "embedding": settings.embedding_backend,
                "sparse": settings.sparse_backend,
                "rerank": settings.rerank_backend,
                "llm": settings.llm_backend,
                "vlm": settings.vlm_backend,
                "visual": settings.visual_backend,
                "chunker": settings.chunker_backend,
                "visual_enabled": settings.visual_enabled,
            },
            "fingerprints": {
                "parser": fingerprints.parser,
                "chunker": fingerprints.chunker,
                "dense": fingerprints.dense,
                "sparse": fingerprints.sparse,
                "rerank": fingerprints.rerank,
                "visual": fingerprints.visual,
                "index": fingerprints.index,
            },
            "python": platform.python_version(),
            "platform": platform.platform(),
            "budgets": {
                "max_retrieval_rounds": settings.max_retrieval_rounds,
                "max_tool_calls": settings.max_tool_calls,
                "max_agent_steps": settings.max_agent_steps,
                "query_deadline_seconds": settings.query_deadline_seconds,
            },
        },
        "summary": summary_rows,
        "records": records,
    }
    if config.ragas:
        report["ragas"] = run_ragas(ragas_records, settings)

    output_dir = Path(config.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "eval_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    _write_csv(output_dir / "eval_summary.csv", summary_rows)
    (output_dir / "eval_report.md").write_text(_render_markdown(report), encoding="utf-8")
    return report


CSV_COLUMNS = [
    "mode",
    "category",
    "n",
    "correctness",
    "completion_rate",
    "abstention_rate",
    "citation_validity",
    "lexical_support",
    "recall_at_8",
    "precision_at_8",
    "mrr",
    "ndcg_at_8",
    "avg_latency_ms",
    "p50_latency_ms",
    "p95_latency_ms",
    "avg_input_tokens",
    "avg_output_tokens",
    "error_rate",
    "forbidden_hits",
]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in CSV_COLUMNS})


def _render_markdown(report: dict[str, Any]) -> str:
    cfg = report["configuration"]
    lines = [
        "# Evaluation report",
        "",
        f"Generated: {report['generated_at']}",
        f"Dataset: `{cfg['dataset']}` (sha256 `{cfg['dataset_sha256'][:16]}…`, {cfg['item_count']} items)",
        f"Modes: {', '.join(cfg['modes'])}; repeats: {cfg['repeats']}",
        f"Config fingerprint: `{cfg['config_fingerprint']}`",
        f"Backends: {json.dumps(cfg['backends'])}",
        "",
        "## Notes",
        *[f"- {note}" for note in report["notes"]],
        "",
        "## Summary",
        "",
        "| Mode | Category | n | Correct | Completion | Recall@8 | MRR | nDCG@8 | Citation valid | Lexical support | p95 ms | Errors |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["summary"]:
        def fmt(value):
            if value is None:
                return "n/a"
            if isinstance(value, float):
                return f"{value:.3f}"
            return str(value)

        lines.append(
            "| {mode} | {category} | {n} | {correctness} | {completion_rate} | {recall} | {mrr} | {ndcg} | {cv} | {ls} | {p95} | {er} |".format(
                mode=row["mode"],
                category=row["category"],
                n=row["n"],
                correctness=fmt(row["correctness"]),
                completion_rate=fmt(row["completion_rate"]),
                recall=fmt(row["recall_at_8"]),
                mrr=fmt(row["mrr"]),
                ndcg=fmt(row["ndcg_at_8"]),
                cv=fmt(row["citation_validity"]),
                ls=fmt(row["lexical_support"]),
                p95=fmt(row["p95_latency_ms"]),
                er=fmt(row["error_rate"]),
            )
        )
    failures = [r for r in report["records"] if not r["correct"]]
    lines += ["", f"## Incorrect / abstained examples ({len(failures)} of {len(report['records'])})", ""]
    for record in failures[:25]:
        lines.append(
            f"- `{record['mode']}` / `{record['item_id']}` ({record['category']}): status={record['status']} "
            f"answer={record['answer'][:120]!r} reference={record['reference_answer']!r} limitations={record['limitations']}"
        )
    if "ragas" in report:
        lines += ["", "## RAGAS", "", f"```json\n{json.dumps(report['ragas'], indent=2)}\n```"]
    return "\n".join(lines) + "\n"


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run the RAG evaluation benchmark.")
    parser.add_argument("--dataset", default="evals/golden.jsonl")
    parser.add_argument("--modes", default="baseline,advanced,agentic")
    parser.add_argument("--output", default="artifacts/eval")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--ragas", action="store_true")
    args = parser.parse_args()
    config = EvalConfig(
        dataset=args.dataset,
        modes=[m.strip() for m in args.modes.split(",") if m.strip()],
        output=args.output,
        repeats=args.repeats,
        limit=args.limit,
        ragas=args.ragas,
    )
    settings = get_settings()
    report = asyncio.run(run_evaluation(settings, build_runtime(settings), config))
    overall = [row for row in report["summary"] if row["category"] == "ALL"]
    print(
        json.dumps(
            {
                "output": args.output,
                "modes": [row["mode"] for row in overall],
                "overall": [
                    {
                        "mode": row["mode"],
                        "n": row["n"],
                        "correctness": row["correctness"],
                        "completion_rate": row["completion_rate"],
                        "recall_at_8": row["recall_at_8"],
                        "latency_p95_ms": row["p95_latency_ms"],
                    }
                    for row in overall
                ],
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
