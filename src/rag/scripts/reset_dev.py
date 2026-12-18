from __future__ import annotations

import argparse
import json

import redis
from qdrant_client import QdrantClient
from sqlalchemy import create_engine, text

from rag.config import get_settings
from rag.storage.objects import ObjectStore

TRUNCATE_SQL = """
TRUNCATE embedding_cache, idempotency_records, outbox, schema_generations, tenants, blobs, documents,
         ingestion_jobs, principals, query_runs, document_grants, document_versions, parse_artifacts, chunks,
         duplicate_candidates, minhash_signatures, query_evidence, query_run_versions, visual_pages
         RESTART IDENTITY CASCADE
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Reset local development data (never for production).")
    parser.add_argument("--yes", action="store_true", help="Confirm wiping local dev DB/Qdrant/MinIO/Redis state")
    args = parser.parse_args()
    settings = get_settings()
    if settings.app_env == "production":
        raise SystemExit("refusing to reset data when APP_ENV=production")
    if not args.yes:
        raise SystemExit("pass --yes to confirm resetting local development state")
    engine = create_engine(settings.migrator_database_url or settings.database_url)
    with engine.begin() as conn:
        conn.execute(text("UPDATE documents SET active_version_id = NULL, desired_version_id = NULL"))
        conn.execute(text("UPDATE document_versions SET predecessor_version_id = NULL"))
        conn.execute(text(TRUNCATE_SQL))

    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)
    dropped: list[str] = []
    candidates = {
        settings.text_collection,
        settings.visual_collection,
        "rag_text_g1",
        "rag_visual_g1",
    }
    for name in sorted(candidates):
        if client.collection_exists(name):
            client.delete_collection(name)
            dropped.append(name)

    store = ObjectStore.from_settings(settings)
    store.ensure_bucket()
    keys = store.list_keys("tenants/")
    for start in range(0, len(keys), 500):
        batch = keys[start : start + 500]
        store.client.delete_objects(Bucket=store.bucket, Delete={"Objects": [{"Key": key} for key in batch]})

    for url in (settings.redis_cache_url, settings.redis_lsh_url):
        try:
            connection = redis.Redis.from_url(url)
            connection.flushdb()
            connection.close()
        except Exception:
            pass

    print(
        json.dumps(
            {
                "reset": True,
                "dropped_collections": dropped,
                "deleted_objects": len(keys),
                "note": "Run `make migrate-local` and `make seed` next.",
            }
        )
    )


if __name__ == "__main__":
    main()
