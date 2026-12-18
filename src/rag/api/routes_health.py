from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from sqlalchemy import text

from rag.api.deps import get_auth, get_runtime
from rag.domain.models import AuthContext
from rag.observability.metrics import metrics
from rag.storage.qdrant_store import ping_redis

health_router = APIRouter(prefix="/health", tags=["health"])
meta_router = APIRouter(tags=["meta"])


@health_router.get("/live")
def health_live() -> dict:
    return {"status": "ok"}


@health_router.get("/ready")
def health_ready(request: Request, runtime=Depends(get_runtime)) -> JSONResponse:
    settings = runtime.settings
    checks: dict[str, dict] = {}
    try:
        with runtime.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        checks["postgres"] = {"ok": True}
    except Exception as exc:  # noqa: BLE001
        checks["postgres"] = {"ok": False, "error": type(exc).__name__}
    checks["minio"] = {"ok": bool(runtime.store.health())}
    checks["qdrant"] = {"ok": bool(runtime.qdrant.health())}
    checks["redis_broker"] = {"ok": ping_redis(settings.redis_broker_url)}
    checks["redis_cache"] = {"ok": ping_redis(settings.redis_cache_url)}
    checks["redis_lsh"] = {"ok": ping_redis(settings.redis_lsh_url)}
    core_ready = all(item["ok"] for item in checks.values())
    body = {
        "status": "ready" if core_ready else "not_ready",
        "checks": checks,
        "optional": {
            "visual": {
                "enabled": settings.visual_enabled,
                "backend": settings.visual_backend,
                "ready": bool(settings.visual_enabled and checks["qdrant"]["ok"]),
            },
            "graph": {"enabled": settings.graph_enabled, "ready": False},
        },
    }
    return JSONResponse(status_code=200 if core_ready else 503, content=body)


@meta_router.get("/capabilities")
def capabilities(
    auth: AuthContext = Depends(get_auth), runtime=Depends(get_runtime)
) -> dict:
    settings = runtime.settings
    try:
        text_exists = runtime.qdrant.client.collection_exists(settings.text_collection)
    except Exception:  # noqa: BLE001
        text_exists = False
    try:
        visual_exists = runtime.qdrant.client.collection_exists(settings.visual_collection)
    except Exception:  # noqa: BLE001
        visual_exists = False
    visual_ready = bool(settings.visual_enabled and visual_exists)
    return {
        "text": {
            "ready": bool(text_exists),
            "collection": settings.text_collection,
            "dense_backend": settings.embedding_backend,
            "sparse_backend": settings.sparse_backend,
            "rerank_backend": settings.rerank_backend,
            "dense_model_fp": runtime.registry.dense.model_fp,
        },
        "visual": {
            "enabled": settings.visual_enabled,
            "backend": settings.visual_backend,
            "ready": visual_ready,
            "reason": None if visual_ready else ("disabled" if not settings.visual_enabled else "collection_not_initialized"),
        },
        "graph": {
            "enabled": settings.graph_enabled,
            "ready": False,
            "reason": "disabled" if not settings.graph_enabled else "not_configured",
        },
        "llm": {"backend": settings.llm_backend},
        "vlm": {"backend": settings.vlm_backend},
        "modes": ["baseline", "advanced", "agentic", "adaptive"],
        "evaluation": {"golden_dataset": "evals/golden.jsonl"},
    }


def _static_metrics(runtime) -> str:
    settings = runtime.settings
    lines = [
        "# TYPE rag_app_info gauge",
        f'rag_app_info{{env="{settings.app_env}",visual_enabled="{str(settings.visual_enabled).lower()}"}} 1',
    ]
    return "\n".join(lines) + "\n"


@meta_router.get("/metrics")
def get_metrics(auth: AuthContext = Depends(get_auth), runtime=Depends(get_runtime)) -> PlainTextResponse:
    body = metrics.render_prometheus() + _static_metrics(runtime)
    return PlainTextResponse(body, media_type="text/plain; version=0.0.4")


@meta_router.get("/evaluation/latest")
def evaluation_latest(auth: AuthContext = Depends(get_auth), runtime=Depends(get_runtime)) -> dict:
    import json
    from pathlib import Path

    path = Path(runtime.settings.eval_report_path)
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists():
        return {"available": False, "path": str(path)}
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "path": str(path), "error": type(exc).__name__}
    return {
        "available": True,
        "path": str(path),
        "generated_at": report.get("generated_at"),
        "configuration": report.get("configuration"),
        "summary": report.get("summary"),
        "notes": report.get("notes"),
        "ragas": report.get("ragas"),
    }
