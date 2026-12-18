from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rag.config import get_settings
from rag.fixtures import FIXTURE_SPECS, write_fixtures


def main() -> None:
    settings = get_settings()
    target = Path(settings.fixtures_dir)
    written = write_fixtures(target)
    manifest_entries = []
    for spec in FIXTURE_SPECS:
        path = written[spec.name]
        manifest_entries.append(
            {
                "name": spec.name,
                "file": spec.filename,
                "source_key": spec.source_key,
                "title": spec.title,
                "mime_type": spec.mime_type,
                "publication_date": spec.publication_date,
                "category": spec.category,
                "synthetic": spec.synthetic,
                "license": "Synthetic fixture generated for this repository; not an official publication.",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "description": spec.description,
            }
        )
    public_sources = [
        {
            "name": "Microsoft FY2024 Annual Report",
            "origin_url": "https://www.microsoft.com/investor/reports/ar24/index.html",
            "publication_date": "2024-07-30",
            "license": "Public company filing; attribution required; not bundled in this repository.",
            "included": False,
            "notes": "Optional real-corpus document. Download manually and register through POST /api/v1/documents.",
        },
        {
            "name": "Alphabet FY2023 Annual Report",
            "origin_url": "https://abc.xyz/assets/investor/static/pdf/2023_alphabet_annual_report.pdf",
            "publication_date": "2024-02-01",
            "license": "Public company filing; attribution required; not bundled in this repository.",
            "included": False,
            "notes": "Optional real-corpus document. Download manually and register through POST /api/v1/documents.",
        },
    ]
    manifest = {
        "schema": "corpus-manifest-v1",
        "notes": "Synthetic fixtures are clearly labeled demonstration data. Real public reports listed separately are not included.",
        "synthetic_fixtures": manifest_entries,
        "public_sources": public_sources,
    }
    manifest_path = Path("data/manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"fixtures_dir": str(target), "files": len(written), "manifest": str(manifest_path)}))


if __name__ == "__main__":
    main()
