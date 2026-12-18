from __future__ import annotations

import hashlib
import importlib.metadata
import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal
from uuid import UUID

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False)

    app_env: str = "local"
    database_url: str = "postgresql+psycopg://rag:CHANGE_ME@localhost:5432/rag"
    migrator_database_url: str = ""
    redis_broker_url: str = "redis://localhost:6379/0"
    redis_cache_url: str = "redis://localhost:6380/0"
    redis_lsh_url: str = "redis://localhost:6380/1"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    minio_endpoint: str = "http://localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket: str = "rag-private"
    minio_region: str = "us-east-1"

    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    vlm_base_url: str = ""
    vlm_api_key: str = ""
    vlm_model: str = ""
    # Remote embedding / rerank endpoints (OpenAI-compatible /embeddings and /rerank).
    # Empty base URL / key fall back to LLM_BASE_URL / LLM_API_KEY (e.g. a single OpenRouter key).
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_dimensions: int | None = None
    embedding_query_instruction: str = ""
    rerank_base_url: str = ""
    rerank_api_key: str = ""

    dense_model_id: str = "BAAI/bge-m3"
    sparse_model_id: str = ""
    reranker_model_id: str = "BAAI/bge-reranker-v2-m3"
    visual_model_id: str = ""
    visual_enabled: bool = False
    graph_enabled: bool = False

    langfuse_host: str = ""
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    trace_content: bool = False

    max_upload_bytes: int = 52_428_800
    max_pdf_pages: int = 250
    max_agent_steps: int = 12
    max_retrieval_rounds: int = 3
    max_tool_calls: int = 10
    query_deadline_seconds: float = 60.0

    embedding_backend: Literal["fixture", "flagembedding", "openai_compatible"] = "fixture"
    sparse_backend: Literal["fixture", "fastembed"] = "fixture"
    rerank_backend: Literal["fixture", "flagembedding", "openai_compatible"] = "fixture"
    llm_backend: Literal["fixture", "openai_compatible"] = "fixture"
    vlm_backend: Literal["fixture", "openai_compatible"] = "fixture"
    visual_backend: Literal["fixture", "colpali"] = "fixture"
    chunker_backend: Literal["hybrid", "deterministic"] = "hybrid"

    embedding_dim: int = 384
    visual_dim: int = 64
    visual_patches_per_page: int = 8
    text_collection: str = "rag_text_g1"
    visual_collection: str = "rag_visual_g1"

    chunk_max_tokens: int = 512
    minhash_num_perm: int = 128
    minhash_threshold: float = 0.85
    minhash_shingle_size: int = 5
    minhash_seed: int = 1
    embedding_batch_size: int = 32
    ocr_enabled: bool = True
    render_scale: float = 1.0
    retrieval_candidate_depth: int = 30
    rerank_top_k: int = 8
    parent_max_tokens: int = 1200
    context_token_budget: int = 6000
    max_output_tokens: int = 1200

    celery_retry_max: int = 3
    lease_seconds: int = 120
    outbox_lease_seconds: int = 60
    retention_days: int = 7
    max_concurrent_queries: int = 8
    max_subquestions: int = 4
    max_concurrent_tools: int = 3

    auth_mode: Literal["demo", "token_map"] = "demo"
    cors_allow_origins: str = ""
    demo_token: str = "demo-token-change-me"
    demo_tenant_id: UUID = UUID("00000000-0000-0000-0000-000000000001")
    demo_principal_subject: str = "demo-owner"
    demo_principal_role: str = "owner"
    # token_map mode: JSON mapping "token" -> {"tenant_id": "...", "subject": "...", "role": "..."}
    token_map_json: str = "{}"

    fixtures_dir: str = "tests/fixtures"
    eval_report_path: str = "artifacts/eval/eval_report.json"

    @field_validator("embedding_dimensions", mode="before")
    @classmethod
    def _blank_embedding_dimensions(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _validate(self) -> Settings:
        if self.app_env == "production":
            missing = [
                name
                for name, value in (
                    ("database_url", self.database_url),
                    ("minio_access_key", self.minio_access_key),
                    ("minio_secret_key", self.minio_secret_key),
                )
                if not value or "CHANGE_ME" in value or value == "minioadmin"
            ]
            if self.auth_mode == "demo":
                missing.append("auth_mode(demo auth not allowed in production)")
            if missing:
                raise ValueError(f"Missing/insecure production secrets: {', '.join(missing)}")
        if not 0.0 < self.minhash_threshold <= 1.0:
            raise ValueError("minhash_threshold must be in (0, 1]")
        if self.max_concurrent_queries < 1:
            raise ValueError("max_concurrent_queries must be >= 1")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


@dataclass(frozen=True)
class Fingerprints:
    parser: str
    chunker: str
    dense: str
    sparse: str
    rerank: str
    visual: str
    llm: str
    vlm: str
    index: str


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=False)


def canonical_hash(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


SECRET_MARKERS = ("secret", "password", "token", "api_key", "access_key", "credential")
TRANSIENT_MARKERS = ("batch", "url", "endpoint", "host")


def config_fingerprint(settings: Settings) -> str:
    data = settings.model_dump(mode="json")
    kept = {
        k: v
        for k, v in data.items()
        if not any(marker in k for marker in SECRET_MARKERS) and not any(m in k for m in TRANSIENT_MARKERS)
    }
    return canonical_hash({"schema": "config-v1", **kept})


def compute_fingerprints(settings: Settings) -> Fingerprints:
    dense_identity: dict[str, Any] = {
        "kind": "dense",
        "schema": "enc-v1",
        "backend": settings.embedding_backend,
        "model_id": settings.dense_model_id if settings.embedding_backend != "fixture" else "fixture-hash-bag-v2",
    }
    if settings.embedding_backend == "fixture":
        dense_identity["dim"] = settings.embedding_dim
    elif settings.embedding_backend == "openai_compatible":
        if settings.embedding_dimensions is not None:
            dense_identity["dimensions"] = settings.embedding_dimensions
        if settings.embedding_query_instruction:
            dense_identity["query_instruction"] = settings.embedding_query_instruction

    sparse_identity: dict[str, Any] = {
        "kind": "sparse",
        "schema": "enc-v1",
        "backend": settings.sparse_backend,
        "model_id": settings.sparse_model_id or ("fixture-token-sparse-v2" if settings.sparse_backend == "fixture" else ""),
    }
    rerank_identity: dict[str, Any] = {
        "kind": "rerank",
        "schema": "rerank-v1",
        "backend": settings.rerank_backend,
        "model_id": settings.reranker_model_id if settings.rerank_backend != "fixture" else "fixture-overlap-v3",
    }
    visual_identity: dict[str, Any] = {
        "kind": "visual",
        "schema": "visual-v1",
        "backend": settings.visual_backend,
        "model_id": settings.visual_model_id if settings.visual_backend != "fixture" else "fixture-page-v1",
        "dim": settings.visual_dim,
        "patches_per_page": settings.visual_patches_per_page,
    }
    llm_identity: dict[str, Any] = {
        "kind": "llm",
        "schema": "llm-v1",
        "backend": settings.llm_backend,
        "model_id": settings.llm_model if settings.llm_backend != "fixture" else "fixture-extractive-v1",
    }
    vlm_identity: dict[str, Any] = {
        "kind": "vlm",
        "schema": "vlm-v1",
        "backend": settings.vlm_backend,
        "model_id": settings.vlm_model if settings.vlm_backend != "fixture" else "fixture-image-qa-v1",
    }
    parser_identity = {
        "kind": "parser",
        "schema": "parser-v1",
        "pipeline": "docling",
        "docling_version": _package_version("docling"),
        "docling_core_version": _package_version("docling-core"),
        "ocr_enabled": settings.ocr_enabled,
        "table_structure": True,
        "render_scale": settings.render_scale,
    }
    chunker_identity = {
        "kind": "chunker",
        "schema": "chunker-v1",
        "backend": settings.chunker_backend,
        "tokenizer_model": settings.dense_model_id,
        "max_tokens": settings.chunk_max_tokens,
        "docling_core_version": _package_version("docling-core"),
    }
    dense = canonical_hash(dense_identity)
    sparse = canonical_hash(sparse_identity)
    rerank = canonical_hash(rerank_identity)
    visual = canonical_hash(visual_identity)
    index_fp = canonical_hash(
        {
            "kind": "index",
            "schema": "index-v1",
            "text_collection": settings.text_collection,
            "visual_collection": settings.visual_collection,
            "dense": dense,
            "sparse": sparse,
            "visual": visual,
        }
    )
    return Fingerprints(
        parser=canonical_hash(parser_identity),
        chunker=canonical_hash(chunker_identity),
        dense=dense,
        sparse=sparse,
        rerank=rerank,
        visual=visual,
        llm=canonical_hash(llm_identity),
        vlm=canonical_hash(vlm_identity),
        index=index_fp,
    )
