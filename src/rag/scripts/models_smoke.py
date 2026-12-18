from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys

from rag.config import compute_fingerprints, get_settings


def _versions() -> dict[str, str]:
    import importlib.metadata

    names = [
        "fastapi",
        "sqlalchemy",
        "psycopg",
        "alembic",
        "qdrant-client",
        "redis",
        "celery",
        "datasketch",
        "docling",
        "docling-core",
        "langgraph",
        "langfuse",
        "pydantic",
        "streamlit",
        "ragas",
        "colpali-engine",
        "torch",
        "transformers",
    ]
    out = {}
    for name in names:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = "not-installed"
    return out


def _check_import(module: str) -> dict:
    try:
        importlib.import_module(module)
        return {"ok": True}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:160]}"}


def run(prewarm: bool) -> dict:
    settings = get_settings()
    fps = compute_fingerprints(settings)
    report: dict = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "settings": {
            "app_env": settings.app_env,
            "embedding_backend": settings.embedding_backend,
            "sparse_backend": settings.sparse_backend,
            "rerank_backend": settings.rerank_backend,
            "llm_backend": settings.llm_backend,
            "vlm_backend": settings.vlm_backend,
            "visual_backend": settings.visual_backend,
            "visual_enabled": settings.visual_enabled,
            "chunker_backend": settings.chunker_backend,
        },
        "fingerprints": {
            "parser": fps.parser,
            "chunker": fps.chunker,
            "dense": fps.dense,
            "sparse": fps.sparse,
            "rerank": fps.rerank,
            "visual": fps.visual,
            "index": fps.index,
        },
        "versions": _versions(),
        "imports": {name: _check_import(name) for name in ["docling", "langgraph", "qdrant_client", "datasketch"]},
        "checks": {},
    }
    checks: dict = report["checks"]
    checks["docling_conversion_ready"] = {"ok": report["imports"]["docling"]["ok"]}

    if settings.chunker_backend == "hybrid":
        try:
            from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer

            tokenizer = HuggingFaceTokenizer.from_pretrained(
                model_name=settings.dense_model_id, max_tokens=settings.chunk_max_tokens
            )
            checks["chunker_tokenizer"] = {"ok": True, "max_tokens": tokenizer.get_max_tokens(), "model": settings.dense_model_id}
        except Exception as exc:  # noqa: BLE001
            checks["chunker_tokenizer"] = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:160]}"}

    if prewarm or settings.embedding_backend != "fixture":
        from rag.models.registry import build_registry

        try:
            registry = build_registry(settings)
            checks["model_registry"] = {
                "ok": True,
                "dense_dimension": registry.dense.dimension,
                "dense_fp": registry.dense.model_fp,
                "sparse_fp": registry.sparse.model_fp,
                "rerank_fp": registry.reranker.model_fp,
            }
            if settings.visual_enabled:
                checks["visual_dimension"] = registry.visual.dimension
        except Exception as exc:  # noqa: BLE001
            checks["model_registry"] = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    else:
        checks["model_registry"] = {"ok": True, "mode": "fixture", "note": "deterministic offline encoders"}

    from rag.storage.qdrant_store import ping_redis

    checks["redis_broker"] = {"ok": ping_redis(settings.redis_broker_url)}
    checks["redis_cache"] = {"ok": ping_redis(settings.redis_cache_url)}
    checks["redis_lsh"] = {"ok": ping_redis(settings.redis_lsh_url)}

    try:
        from sqlalchemy import text

        from rag.storage.db import build_engine

        engine = build_engine(settings)
        with engine.connect() as conn:
            conn.execute(text("select 1"))
        engine.dispose()
        checks["postgres"] = {"ok": True}
    except Exception as exc:  # noqa: BLE001
        checks["postgres"] = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:160]}"}

    try:
        from rag.storage.objects import ObjectStore

        checks["minio"] = {"ok": ObjectStore.from_settings(settings).health()}
    except Exception as exc:  # noqa: BLE001
        checks["minio"] = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:160]}"}

    try:
        from rag.storage.qdrant_store import QdrantStore

        checks["qdrant"] = {"ok": QdrantStore.from_settings(settings).health()}
    except Exception as exc:  # noqa: BLE001
        checks["qdrant"] = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:160]}"}

    infra_keys = {"redis_broker", "redis_cache", "redis_lsh", "postgres", "minio", "qdrant"}
    report["ok"] = all(
        (value.get("ok", True) if isinstance(value, dict) else bool(value))
        for key, value in checks.items()
        if key not in infra_keys
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prewarm", action="store_true")
    args = parser.parse_args()
    report = run(args.prewarm)
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
