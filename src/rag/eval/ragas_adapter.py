from __future__ import annotations

from typing import Any

from rag.config import Settings


def run_ragas(records: list[dict[str, Any]], settings: Settings) -> dict[str, Any]:
    """Optional RAGAS adapter. Text-only metrics are never used to assert visual grounding."""
    if settings.llm_backend == "fixture":
        return {"status": "skipped", "reason": "llm_backend=fixture (RAGAS requires a configured judge model)"}
    try:
        from ragas import EvaluationDataset, evaluate
    except Exception as exc:  # noqa: BLE001
        return {"status": "skipped", "reason": f"ragas unavailable: {type(exc).__name__}"}
    try:
        from ragas.metrics import (
            Faithfulness,
            LLMContextPrecisionWithReference,
            LLMContextRecall,
            ResponseRelevancy,
        )
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "reason": f"ragas metric imports failed: {type(exc).__name__}"}

    samples = []
    for record in records:
        if not record.get("answerable") or record.get("category") == "visual":
            continue
        samples.append(
            {
                "user_input": record["question"],
                "response": record["answer"],
                "retrieved_contexts": record.get("retrieved_contexts") or [],
                "reference": record.get("reference_answer") or "",
                "reference_contexts": record.get("reference_contexts") or [],
            }
        )
    if not samples:
        return {"status": "skipped", "reason": "no eligible text samples", "sample_count": 0}
    try:
        dataset = EvaluationDataset.from_list(samples)
        result = evaluate(
            dataset,
            metrics=[Faithfulness(), ResponseRelevancy(), LLMContextRecall(), LLMContextPrecisionWithReference()],
        )
        if not hasattr(result, "to_pandas"):
            return {"status": "error", "reason": "RAGAS result did not expose to_pandas"}
        frame = result.to_pandas()
        return {
            "status": "ok",
            "sample_count": len(samples),
            "metrics": {key: float(value) for key, value in frame.mean(numeric_only=True).items()},
            "judge_model": settings.llm_model,
            "note": "Text-only judge metrics; visual grounding requires VLM or human review.",
        }
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "reason": f"{type(exc).__name__}: {str(exc)[:160]}"}
