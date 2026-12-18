from __future__ import annotations

import argparse
import json
from pathlib import Path
from uuid import UUID

from rag.config import compute_fingerprints, get_settings
from rag.fixtures import SEED_ORDER, SPECS_BY_NAME, write_fixtures
from rag.ingestion.indexer import run_ingestion_job
from rag.ingestion.service import admit_upload
from rag.runtime import Runtime, bootstrap_runtime, build_runtime
from rag.security.auth import resolve_auth
from rag.security.upload import validate_upload_path
from rag.storage import repositories as repo


def seed(
    runtime: Runtime | None = None,
    *,
    include_scan: bool | None = None,
    process_jobs: bool = True,
) -> dict:
    runtime = runtime or build_runtime(get_settings())
    settings = runtime.settings
    fixtures_dir = Path(settings.fixtures_dir)
    missing = [spec.filename for spec in SPECS_BY_NAME.values() if not (fixtures_dir / spec.filename).exists()]
    if missing:
        write_fixtures(fixtures_dir)
    bootstrap_runtime(runtime)

    include_scan = settings.ocr_enabled if include_scan is None else include_scan
    fingerprints = compute_fingerprints(settings)
    summary: dict = {"documents": [], "processed": 0, "skipped_existing": 0, "failed": 0}
    tenant_id = settings.demo_tenant_id

    for name in SEED_ORDER:
        if name == "scanned_archive" and not include_scan:
            continue
        spec = SPECS_BY_NAME[name]
        path = fixtures_dir / spec.filename
        valid = validate_upload_path(path, spec.filename, spec.mime_type, settings)
        with runtime.session_factory() as session:
            auth = resolve_auth(settings.demo_token, settings, session)
            document = repo.find_document_by_source_key(session, tenant_id, spec.source_key)
            if document is not None:
                versions = repo.list_versions(session, tenant_id, document.id)
                existing = None
                for version in versions:
                    blob = repo.get_blob(session, tenant_id, version.blob_id)
                    same_pipeline = (
                        version.parser_fp == fingerprints.parser
                        and version.chunker_fp == fingerprints.chunker
                        and version.index_fp == fingerprints.index
                    )
                    if (
                        blob is not None
                        and blob.sha256 == valid.sha256
                        and version.status in ("READY", "SUPERSEDED")
                        and same_pipeline
                    ):
                        existing = version
                        break
                if existing is not None:
                    summary["skipped_existing"] += 1
                    summary["documents"].append(
                        {
                            "name": name,
                            "source_key": spec.source_key,
                            "document_id": str(document.id),
                            "version_id": str(existing.id),
                            "version_no": existing.version_no,
                            "status": existing.status,
                            "skipped": True,
                        }
                    )
                    continue
            admission = admit_upload(
                session,
                settings,
                runtime.store,
                auth,
                valid,
                title=spec.title,
                source_key=spec.source_key,
                idempotency_key=f"seed:{spec.source_key}:{valid.sha256[:16]}",
                doc_metadata={
                    "publication_date": spec.publication_date,
                    "source_uri": f"synthetic://{spec.source_key}",
                    "synthetic": True,
                    "license": "Synthetic fixture generated for this repository; not an official publication.",
                },
            )
        body = admission.body
        outcome = None
        if process_jobs and admission.status_code == 202 and body.get("job_id"):
            outcome = run_ingestion_job(UUID(body["job_id"]), runtime)
            summary["processed"] += 1
            if outcome in ("failed", "retrying"):
                summary["failed"] += 1
        entry = {
            "name": name,
            "source_key": spec.source_key,
            "document_id": body.get("document_id"),
            "version_id": body.get("version_id"),
            "job_id": body.get("job_id"),
            "status_code": admission.status_code,
            "exact_reuse": body.get("exact_reuse"),
            "outcome": outcome,
        }
        summary["documents"].append(entry)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-scan", action="store_true")
    parser.add_argument("--no-process", action="store_true")
    args = parser.parse_args()
    settings = get_settings()
    runtime = build_runtime(settings)
    summary = seed(runtime, include_scan=not args.no_scan, process_jobs=not args.no_process)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
