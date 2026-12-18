from __future__ import annotations

import os
from collections.abc import Callable

import pytest

os.environ.setdefault("DATABASE_URL", "postgresql+psycopg://rag_app:rag_local_dev@localhost:5432/rag")
os.environ.setdefault("MIGRATOR_DATABASE_URL", "postgresql+psycopg://rag_migrator:rag_local_dev@localhost:5432/rag")
os.environ.setdefault("REDIS_BROKER_URL", "redis://localhost:6379/0")
os.environ.setdefault("REDIS_CACHE_URL", "redis://localhost:6380/0")
os.environ.setdefault("REDIS_LSH_URL", "redis://localhost:6380/1")
os.environ.setdefault("QDRANT_URL", "http://localhost:6333")
os.environ.setdefault("MINIO_ENDPOINT", "http://localhost:9000")
os.environ.setdefault("MINIO_ACCESS_KEY", "rag_minio_dev")
os.environ.setdefault("MINIO_SECRET_KEY", "rag_minio_dev_secret")
os.environ.setdefault("MINIO_BUCKET", "rag-private")

from tests.helpers import TestEnv, build_test_env, cleanup_test_env, ensure_fixtures  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def fixtures_dir():
    return ensure_fixtures()


@pytest.fixture(scope="session")
def migrated_schema() -> None:
    from alembic.config import Config

    from alembic import command

    cfg = Config("alembic.ini")
    command.upgrade(cfg, "head")


@pytest.fixture
def make_env(migrated_schema) -> Callable[..., TestEnv]:
    created: list[TestEnv] = []

    def _make(**overrides) -> TestEnv:
        env = build_test_env(**overrides)
        created.append(env)
        return env

    yield _make
    for env in created:
        cleanup_test_env(env)
