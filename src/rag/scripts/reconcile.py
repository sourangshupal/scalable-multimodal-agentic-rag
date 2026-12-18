from __future__ import annotations

import json

from rag.config import get_settings
from rag.ingestion.reconcile import reconcile_all
from rag.runtime import build_runtime


def main() -> None:
    runtime = build_runtime(get_settings())
    summary = reconcile_all(runtime)
    print(json.dumps(summary, default=str))


if __name__ == "__main__":
    main()
