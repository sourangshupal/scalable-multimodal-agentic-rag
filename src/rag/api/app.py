from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager

import structlog
from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag.api.routes_documents import router as documents_router
from rag.api.routes_evidence import router as evidence_router
from rag.api.routes_health import health_router, meta_router
from rag.api.routes_jobs import router as jobs_router
from rag.api.routes_queries import router as queries_router
from rag.config import Settings, get_settings
from rag.domain.errors import RagError
from rag.observability.logging import configure_logging
from rag.observability.tracing import get_tracer
from rag.runtime import Runtime, build_runtime

logger = structlog.get_logger(__name__)


def _error_response(status_code: int, code: str, message: str, request: Request, *, retryable: bool = False, headers: dict | None = None) -> JSONResponse:
    body = {
        "error": {
            "code": code,
            "message": message,
            "request_id": getattr(request.state, "request_id", None),
            "retryable": retryable,
        }
    }
    return JSONResponse(status_code=status_code, content=body, headers=headers)


def create_app(settings: Settings | None = None, runtime: Runtime | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(json_output=settings.app_env != "local")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        rt = runtime or build_runtime(settings)
        app.state.runtime = rt
        app.state.query_semaphore = asyncio.Semaphore(rt.settings.max_concurrent_queries)
        yield
        try:
            get_tracer(rt.settings).flush()
        except Exception:  # noqa: BLE001
            pass

    app = FastAPI(
        title="Scalable Multimodal Agentic RAG",
        version="0.1.0",
        description="Knowledge assistant API: ingestion, hybrid/visual retrieval, agentic RAG with citations and evaluation.",
        lifespan=lifespan,
    )

    origins = [origin.strip() for origin in settings.cors_allow_origins.split(",") if origin.strip()]
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Authorization", "Content-Type", "Idempotency-Key", "X-Request-ID"],
        )

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    @app.exception_handler(RagError)
    async def rag_error_handler(request: Request, exc: RagError) -> JSONResponse:
        headers = {"Retry-After": "1"} if exc.status_code == 429 else None
        return _error_response(exc.status_code, exc.code, exc.message, request, retryable=exc.retryable, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        message = "; ".join(
            f"{'.'.join(str(part) for part in error.get('loc', [])[1:] or ['request'])}: {error.get('msg', 'invalid')}"
            for error in exc.errors()[:5]
        )
        return _error_response(422, "VALIDATION_ERROR", message or "Request validation failed", request)

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code_map = {401: "UNAUTHENTICATED", 403: "FORBIDDEN", 404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED", 409: "CONFLICT"}
        code = code_map.get(exc.status_code, "HTTP_ERROR")
        message = str(exc.detail) if exc.detail else "Request failed"
        return _error_response(exc.status_code, code, message, request)

    @app.exception_handler(Exception)
    async def unhandled_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled_api_error", request_id=getattr(request.state, "request_id", None))
        return _error_response(500, "INTERNAL_ERROR", "Internal server error", request)

    app.include_router(health_router)
    api_router = APIRouter(prefix="/api/v1")
    api_router.include_router(documents_router)
    api_router.include_router(jobs_router)
    api_router.include_router(queries_router)
    api_router.include_router(evidence_router)
    api_router.include_router(meta_router)
    app.include_router(api_router)
    return app


app = create_app()
