from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

from rag.config import Settings
from rag.fixtures import FIXTURE_SPECS, SPECS_BY_NAME, write_fixtures
from rag.ingestion.indexer import run_ingestion_job
from rag.ingestion.service import admit_upload
from rag.models.registry import build_registry
from rag.runtime import Runtime, bootstrap_runtime, build_runtime
from rag.security.auth import resolve_auth
from rag.security.upload import validate_upload_path

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"


def ensure_fixtures() -> Path:
    missing = [spec.filename for spec in FIXTURE_SPECS if not (FIXTURE_DIR / spec.filename).exists()]
    if missing:
        write_fixtures(FIXTURE_DIR)
    return FIXTURE_DIR


@dataclass
class TestEnv:
    __test__ = False
    runtime: Runtime
    settings: Settings
    token_a: str
    token_b: str
    tenant_a: UUID
    tenant_b: UUID
    token_a_reader: str | None = None
    tenant_a_reader: UUID | None = None

    def auth(self, token: str | None = None):
        with self.runtime.session_factory() as session:
            return resolve_auth(token or self.token_a, self.settings, session)


def build_test_env(**overrides) -> TestEnv:
    registry_overrides = overrides.pop("registry_overrides", None)
    tenant_a = uuid.uuid4()
    tenant_b = uuid.uuid4()
    token_a = f"tok-a-{uuid.uuid4().hex}"
    token_b = f"tok-b-{uuid.uuid4().hex}"
    token_a_reader = f"tok-ar-{uuid.uuid4().hex}"
    token_map = {
        token_a: {"tenant_id": str(tenant_a), "subject": "owner-a", "role": "owner"},
        token_b: {"tenant_id": str(tenant_b), "subject": "owner-b", "role": "owner"},
        token_a_reader: {"tenant_id": str(tenant_a), "subject": "reader-a", "role": "member"},
    }
    suffix = uuid.uuid4().hex[:10]
    base: dict = {
        "app_env": "local",
        "database_url": "postgresql+psycopg://rag_app:rag_local_dev@localhost:5432/rag",
        "migrator_database_url": "postgresql+psycopg://rag_migrator:rag_local_dev@localhost:5432/rag",
        "redis_broker_url": "redis://localhost:6379/0",
        "redis_cache_url": "redis://localhost:6380/0",
        "redis_lsh_url": "redis://localhost:6380/1",
        "qdrant_url": "http://localhost:6333",
        "minio_endpoint": "http://localhost:9000",
        "minio_access_key": "rag_minio_dev",
        "minio_secret_key": "rag_minio_dev_secret",
        "minio_bucket": "rag-private",
        "auth_mode": "token_map",
        "token_map_json": __import__("json").dumps(token_map),
        "demo_token": "demo-token-local-dev",
        "embedding_backend": "fixture",
        "sparse_backend": "fixture",
        "rerank_backend": "fixture",
        "llm_backend": "fixture",
        "vlm_backend": "fixture",
        "visual_backend": "fixture",
        "chunker_backend": "hybrid",
        "visual_enabled": False,
        "ocr_enabled": False,
        "text_collection": f"test_text_{suffix}",
        "visual_collection": f"test_visual_{suffix}",
        "fixtures_dir": str(ensure_fixtures()),
    }
    base.update(overrides)
    if base.get("auth_mode") == "demo":
        demo_tenant = uuid.uuid4()
        demo_token = f"demo-{uuid.uuid4().hex}"
        base.setdefault("demo_tenant_id", str(demo_tenant))
        base.setdefault("demo_token", demo_token)
        base.setdefault("demo_principal_subject", "owner-demo")
        base.setdefault("demo_principal_role", "owner")
        tenant_a = UUID(str(base["demo_tenant_id"]))
        token_a = str(base["demo_token"])
        token_a_reader = token_a
    settings = Settings(**base, _env_file=None)
    registry = build_registry(settings, overrides=registry_overrides)
    runtime = build_runtime(settings, registry=registry)
    bootstrap_runtime(runtime)
    return TestEnv(
        runtime=runtime,
        settings=settings,
        token_a=token_a,
        token_b=token_b,
        tenant_a=tenant_a,
        tenant_b=tenant_b,
        token_a_reader=token_a_reader,
        tenant_a_reader=tenant_a,
    )


def cleanup_test_env(env: TestEnv) -> None:
    try:
        for collection in (env.settings.text_collection, env.settings.visual_collection):
            if env.runtime.qdrant.client.collection_exists(collection):
                env.runtime.qdrant.client.delete_collection(collection)
        env.runtime.engine.dispose()
    except Exception:
        pass


def upload_and_ingest(
    env: TestEnv,
    *,
    fixture_name: str = "policy_v1",
    path: Path | None = None,
    token: str | None = None,
    title: str | None = None,
    source_key: str | None = None,
    idempotency_key: str | None = None,
    process: bool = True,
    doc_metadata: dict | None = None,
    document_id: UUID | None = None,
    expected_active_version_id: UUID | None = None,
) -> SimpleNamespace:
    spec = SPECS_BY_NAME[fixture_name]
    file_path = path or (FIXTURE_DIR / spec.filename)
    valid = validate_upload_path(file_path, spec.filename, spec.mime_type, env.settings)
    with env.runtime.session_factory() as session:
        auth = resolve_auth(token or env.token_a, env.settings, session)
        admission = admit_upload(
            session,
            env.settings,
            env.runtime.store,
            auth,
            valid,
            title=title or spec.title,
            source_key=source_key if source_key is not None else spec.source_key,
            idempotency_key=idempotency_key,
            document_id=document_id,
            expected_active_version_id=expected_active_version_id,
            doc_metadata=doc_metadata
            or {"publication_date": spec.publication_date, "source_uri": f"synthetic://{spec.source_key}", "synthetic": True},
        )
    outcome = None
    body = admission.body
    if process and admission.status_code == 202 and body.get("job_id"):
        outcome = run_ingestion_job(UUID(body["job_id"]), env.runtime)
    return SimpleNamespace(admission=admission, body=body, outcome=outcome)
