from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from rag.config import Settings, get_settings
from rag.models.registry import ModelRegistry, build_registry
from rag.storage import repositories as repo
from rag.storage.db import build_engine, build_session_factory
from rag.storage.objects import ObjectStore
from rag.storage.qdrant_store import QdrantStore


@dataclass
class Runtime:
    settings: Settings
    registry: ModelRegistry
    engine: Engine
    session_factory: sessionmaker[Session]
    store: ObjectStore
    qdrant: QdrantStore


def build_runtime(
    settings: Settings | None = None,
    *,
    registry: ModelRegistry | None = None,
    engine: Engine | None = None,
    session_factory: sessionmaker[Session] | None = None,
    store: ObjectStore | None = None,
    qdrant: QdrantStore | None = None,
) -> Runtime:
    settings = settings or get_settings()
    registry = registry or build_registry(settings)
    engine = engine or build_engine(settings)
    session_factory = session_factory or build_session_factory(engine)
    store = store or ObjectStore.from_settings(settings)
    qdrant = qdrant or QdrantStore.from_settings(settings)
    return Runtime(
        settings=settings,
        registry=registry,
        engine=engine,
        session_factory=session_factory,
        store=store,
        qdrant=qdrant,
    )


def bootstrap_runtime(runtime: Runtime) -> None:
    """Create the private bucket, vector collections, generation records and demo identity (idempotent)."""
    settings = runtime.settings
    runtime.store.ensure_bucket()
    visual_dim = runtime.registry.visual.dimension if settings.visual_enabled else None
    runtime.qdrant.ensure_collections(runtime.registry.dense.dimension, visual_dim)
    with runtime.session_factory() as session:
        repo.ensure_schema_generation(
            session,
            settings.text_collection,
            "text",
            settings.text_collection,
            runtime.registry.fingerprints.dense,
            runtime.registry.fingerprints.index,
        )
        repo.ensure_schema_generation(
            session,
            settings.visual_collection,
            "visual",
            settings.visual_collection,
            runtime.registry.fingerprints.visual,
            runtime.registry.fingerprints.index,
        )
        if settings.auth_mode == "demo":
            repo.upsert_tenant(session, settings.demo_tenant_id, "demo")
            repo.get_or_create_principal(
                session, settings.demo_tenant_id, settings.demo_principal_subject, settings.demo_principal_role
            )
        session.commit()
