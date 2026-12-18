from __future__ import annotations

import json

from rag.config import get_settings
from rag.runtime import bootstrap_runtime, build_runtime


def main() -> None:
    settings = get_settings()
    from alembic.config import Config

    from alembic import command

    config = Config("alembic.ini")
    config.set_main_option("sqlalchemy.url", settings.migrator_database_url or settings.database_url)
    command.upgrade(config, "head")
    runtime = build_runtime(settings)
    bootstrap_runtime(runtime)
    print(
        json.dumps(
            {
                "status": "ok",
                "migrated": True,
                "text_collection": runtime.qdrant.text_collection,
                "visual_collection": runtime.qdrant.visual_collection,
                "visual_enabled": settings.visual_enabled,
                "bucket": settings.minio_bucket,
            }
        )
    )


if __name__ == "__main__":
    main()
