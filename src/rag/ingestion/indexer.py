from __future__ import annotations

import json
import os
import tempfile
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar
from uuid import UUID

import structlog
from sqlalchemy.orm import Session

from rag.domain.errors import PermanentIngestionError, TransientIngestionError
from rag.domain.ids import chunk_id, point_id, sha256_bytes, visual_point_id
from rag.domain.models import VersionStatus
from rag.domain.ports import SparseVec
from rag.ingestion import dedup
from rag.ingestion.chunking import build_chunks
from rag.ingestion.diff import compare_multisets
from rag.ingestion.docling_pipeline import (
    ParsedDocument,
    load_page_images,
    load_parse_artifacts,
    parse_document,
    persist_parse_artifacts,
)
from rag.ingestion.fingerprint import suffix_for_mime
from rag.ingestion.lifecycle import complete_activation, fail_job, mark_version_processing
from rag.runtime import Runtime
from rag.storage import keys
from rag.storage import repositories as repo
from rag.storage.qdrant_store import TextPoint, VisualPoint, tenant_version_filter

logger = structlog.get_logger(__name__)

T = TypeVar("T")


class _Abort(Exception):
    def __init__(self, outcome: str) -> None:
        super().__init__(outcome)
        self.outcome = outcome


def _transient[T](fn: Callable[..., T], *args: Any, code: str = "UPSTREAM_TRANSIENT", **kwargs: Any) -> T:
    try:
        return fn(*args, **kwargs)
    except (TransientIngestionError, PermanentIngestionError, _Abort):
        raise
    except Exception as exc:  # noqa: BLE001 - normalised to a retryable ingestion error
        raise TransientIngestionError(
            f"{code}: {type(exc).__name__}: {str(exc)[:180]}", code=code
        ) from exc


def _publication_ts(doc_metadata: dict[str, Any] | None) -> int | None:
    raw = (doc_metadata or {}).get("publication_date")
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(str(raw))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return int(parsed.timestamp())


def _dense_to_bytes(vector: list[float]) -> bytes:
    import numpy as np

    return np.asarray(vector, dtype="<f4").tobytes()


def _dense_from_bytes(raw: bytes, dimension: int) -> list[float] | None:
    import numpy as np

    if len(raw) != dimension * 4:
        return None
    return np.frombuffer(raw, dtype="<f4").astype("f4").tolist()


def _sparse_to_bytes(vec: SparseVec) -> bytes:
    return json.dumps({"indices": vec.indices, "values": vec.values}).encode("utf-8")


def _sparse_from_bytes(raw: bytes) -> SparseVec | None:
    try:
        payload = json.loads(raw.decode("utf-8"))
        return SparseVec(indices=list(payload["indices"]), values=list(payload["values"]))
    except Exception:
        return None


def _manifest_with_artifact_keys(manifest_obj: dict[str, Any], artifact) -> dict[str, Any]:
    enriched = dict(manifest_obj)
    enriched["docling_json_key"] = artifact.docling_json_key
    enriched["normalized_text_key"] = artifact.normalized_text_key
    return enriched


class _EmbeddingHelper:
    """Verified embedding cache reads/writes scoped to (tenant, modality, model_fp, input_hash)."""

    def __init__(self, runtime: Runtime, session: Session, tenant_id: UUID) -> None:
        self.runtime = runtime
        self.session = session
        self.tenant_id = tenant_id
        self.store = runtime.store
        self.settings = runtime.settings
        self.registry = runtime.registry

    def get_dense(self, modality: str, input_hash: str) -> list[float] | None:
        fp = self.registry.dense.model_fp
        row = repo.get_embedding_cache(self.session, self.tenant_id, modality, fp, input_hash)
        if row is None:
            return None
        raw = _transient(self.store.get_bytes, row.object_key, code="EMBEDDING_CACHE_READ")
        if sha256_bytes(raw) != row.checksum:
            return None
        return _dense_from_bytes(raw, row.dimension)

    def put_dense(self, modality: str, input_hash: str, vector: list[float]) -> None:
        fp = self.registry.dense.model_fp
        raw = _dense_to_bytes(vector)
        checksum = sha256_bytes(raw)
        key = keys.embedding_key(self.tenant_id, fp, modality, input_hash)
        _transient(self.store.put_bytes, key, raw, "application/octet-stream", code="EMBEDDING_CACHE_WRITE")
        repo.upsert_embedding_cache(
            self.session, self.tenant_id, modality, fp, input_hash, key, len(vector), "float32", checksum
        )

    def get_sparse(self, modality: str, input_hash: str) -> SparseVec | None:
        fp = self.registry.sparse.model_fp
        row = repo.get_embedding_cache(self.session, self.tenant_id, modality, fp, input_hash)
        if row is None:
            return None
        raw = _transient(self.store.get_bytes, row.object_key, code="EMBEDDING_CACHE_READ")
        if sha256_bytes(raw) != row.checksum:
            return None
        return _sparse_from_bytes(raw)

    def put_sparse(self, modality: str, input_hash: str, vec: SparseVec) -> None:
        fp = self.registry.sparse.model_fp
        raw = _sparse_to_bytes(vec)
        checksum = sha256_bytes(raw)
        key = keys.embedding_key(self.tenant_id, fp, modality, input_hash)
        _transient(self.store.put_bytes, key, raw, "application/octet-stream", code="EMBEDDING_CACHE_WRITE")
        repo.upsert_embedding_cache(
            self.session, self.tenant_id, modality, fp, input_hash, key, len(vec.indices), "sparse-json", checksum
        )


def _encode_batched(encoder: Any, texts: list[str], batch_size: int, *, code: str) -> list[Any]:
    results: list[Any] = []
    for start in range(0, len(texts), max(1, batch_size)):
        batch = texts[start : start + max(1, batch_size)]
        try:
            results.extend(encoder.encode_documents(batch))
        except Exception as exc:  # noqa: BLE001 - model errors are retryable then failed
            raise TransientIngestionError(f"{code}: {type(exc).__name__}: {str(exc)[:180]}", code=code) from exc
    return results


def run_ingestion_job(job_id: UUID, runtime: Runtime, *, worker_id: str | None = None) -> str:
    settings = runtime.settings
    registry = runtime.registry
    fp = registry.fingerprints
    store = runtime.store
    qdrant = runtime.qdrant
    worker_id = worker_id or f"worker-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    session = runtime.session_factory()
    metrics: dict[str, Any] = {}
    job_row = None
    tenant_id: UUID | None = None
    try:
        job_row = repo.claim_job(session, job_id, worker_id, settings.lease_seconds)
        if job_row is None:
            return "skipped"
        tenant_id = job_row.tenant_id
        version_id = job_row.version_id
        document_id = job_row.document_id
        fencing_token = int(job_row.fencing_token)

        version = repo.get_version(session, tenant_id, version_id)
        document = repo.get_document(session, tenant_id, document_id)
        if version is None or document is None:
            raise PermanentIngestionError("Job references missing document or version", code="MISSING_ENTITY")
        assert version is not None and document is not None
        manifest_version_no = version.version_no
        blob = repo.get_blob(session, tenant_id, version.blob_id)
        if blob is None:
            raise PermanentIngestionError("Job references missing blob", code="MISSING_BLOB")
        session.commit()
        mark_version_processing(session, tenant_id, version_id)

        def check_fence(stage: str, counters: dict[str, Any]) -> None:
            current = repo.job_fence_valid(session, job_id, worker_id, fencing_token)
            if current is None:
                fresh = repo.get_job(session, tenant_id, job_id)
                state = fresh.state if fresh is not None else None
                session.rollback()
                raise _Abort("cancelled" if state == "CANCELLED" else "fence_lost")
            repo.extend_job_lease(session, job_id, worker_id, fencing_token, settings.lease_seconds)
            ok = repo.update_job_progress(session, job_id, fencing_token, stage, counters)
            if not ok:
                fresh = repo.get_job(session, tenant_id, job_id)
                state = fresh.state if fresh is not None else None
                session.rollback()
                raise _Abort("cancelled" if state == "CANCELLED" else "fence_lost")
            metrics["last_stage"] = stage

        check_fence("fingerprint", {"parser_fp": fp.parser[:12], "chunker_fp": fp.chunker[:12], "index_fp": fp.index[:12]})

        # ---- parse (parse artifact cache) ----
        artifact = repo.get_parse_artifact(session, tenant_id, blob.id, fp.parser)
        parsed: ParsedDocument
        parse_cache_hit = False
        if artifact is not None and artifact.status == "ready":
            manifest_obj = json.loads(
                _transient(store.get_bytes, artifact.manifest_key, code="OBJECT_STORE_READ").decode("utf-8")
            )
            parsed = load_parse_artifacts(store, _manifest_with_artifact_keys(manifest_obj, artifact))
            parse_cache_hit = True
            session.commit()
        else:
            tmp_dir = Path(tempfile.mkdtemp(prefix="rag-parse-"))
            tmp_path = tmp_dir / f"source{suffix_for_mime(blob.mime_type)}"
            raw_bytes = _transient(store.get_bytes, blob.object_key, code="OBJECT_STORE_READ")
            tmp_path.write_bytes(raw_bytes)
            session.commit()
            try:
                parsed = parse_document(tmp_path, blob.mime_type, settings, source_sha256=blob.sha256, parser_fp=fp.parser)
            finally:
                tmp_path.unlink(missing_ok=True)
                try:
                    tmp_dir.rmdir()
                except OSError:
                    pass
            stored_keys = _transient(
                persist_parse_artifacts, store, tenant_id, blob.sha256, fp.parser, parsed, code="OBJECT_STORE_WRITE"
            )
            artifact, created = repo.create_parse_artifact_if_absent(
                session,
                tenant_id,
                blob.id,
                fp.parser,
                stored_keys["docling_json_key"],
                stored_keys["normalized_text_key"],
                stored_keys["manifest_key"],
                status="ready",
            )
            session.commit()
            if not created and artifact.status == "ready":
                manifest_obj = json.loads(
                    _transient(store.get_bytes, artifact.manifest_key, code="OBJECT_STORE_READ").decode("utf-8")
                )
                parsed = load_parse_artifacts(store, _manifest_with_artifact_keys(manifest_obj, artifact))
                parse_cache_hit = True
        metrics["parse_cache_hit"] = parse_cache_hit
        metrics["page_count"] = int(parsed.manifest.get("page_count", 0))
        metrics["parse_warnings"] = list(parsed.manifest.get("warnings", []))
        version = repo.get_version(session, tenant_id, version_id)
        if version is not None:
            version.parsed_artifact_key = artifact.manifest_key
        session.commit()
        check_fence("parse", {"parse_cache_hit": parse_cache_hit, "pages": metrics["page_count"], "warnings": len(metrics["parse_warnings"])})

        # ---- dedup ----
        scheme_fp = dedup.minhash_scheme_fp(settings)
        mh, shingle_count, normalized_hash = dedup.build_minhash(parsed.normalized_text, settings)
        repo.upsert_minhash_signature(
            session, tenant_id, version_id, scheme_fp, dedup.serialize_minhash(mh), shingle_count, normalized_hash
        )
        session.commit()
        dedup_counters: dict[str, Any] = {"shingle_count": shingle_count, "candidates": 0}
        if shingle_count > 0:
            try:
                lsh = dedup.build_lsh(settings, tenant_id, scheme_fp)
                candidate_ids = dedup.query_candidates(lsh, mh, version_id)
                if not candidate_ids:
                    others = [
                        row for row in repo.list_minhash_signatures(session, tenant_id, scheme_fp) if row.version_id != version_id
                    ]
                    if others and not dedup.lsh_has_data(settings, tenant_id, scheme_fp):
                        dedup.rebuild_lsh(session, settings, tenant_id, scheme_fp)
                        lsh = dedup.build_lsh(settings, tenant_id, scheme_fp)
                        candidate_ids = dedup.query_candidates(lsh, mh, version_id)
                for candidate_id in candidate_ids:
                    candidate_sig = repo.get_minhash_signature(session, tenant_id, candidate_id, scheme_fp)
                    candidate_version = repo.get_version(session, tenant_id, candidate_id)
                    if candidate_sig is None or candidate_version is None:
                        continue
                    candidate_document = repo.get_document(session, tenant_id, candidate_version.document_id)
                    if candidate_document is None or candidate_document.lifecycle != "active":
                        continue
                    estimated = float(mh.jaccard(dedup.deserialize_minhash(bytes(candidate_sig.signature), settings)))
                    repo.upsert_duplicate_candidate(
                        session, tenant_id, version_id, candidate_id, scheme_fp, estimated
                    )
                    dedup_counters["candidates"] += 1
                dedup.index_signature(lsh, version_id, mh)
                session.commit()
            except Exception as exc:  # noqa: BLE001 - LSH is advisory; must not break exact lifecycle
                session.rollback()
                logger.warning("lsh_stage_failed", job_id=str(job_id), error=type(exc).__name__)
                dedup_counters["lsh_error"] = type(exc).__name__
        metrics["dedup"] = dict(dedup_counters)
        check_fence("dedup", dedup_counters)

        # ---- chunk ----
        drafts = build_chunks(
            parsed.docling_json,
            parsed.manifest,
            parsed.table_payloads,
            parsed.figure_payloads,
            settings,
            fp.chunker,
        )
        records: list[dict[str, Any]] = []
        chunk_rows: list[dict[str, Any]] = []
        for draft in drafts:
            cid = chunk_id(tenant_id, version_id, draft.modality, draft.ordinal, fp.chunker)
            pid = point_id(tenant_id, version_id, cid, registry.dense.model_fp)
            records.append({"draft": draft, "chunk_id": cid, "point_id": pid})
            chunk_rows.append(
                {
                    "id": cid,
                    "tenant_id": tenant_id,
                    "document_id": document_id,
                    "version_id": version_id,
                    "ordinal": draft.ordinal,
                    "modality": draft.modality,
                    "section_path": draft.section_path,
                    "page_start": draft.page_start,
                    "page_end": draft.page_end,
                    "content_hash": draft.content_hash,
                    "embedding_input_hash": draft.embedding_input_hash,
                    "text": draft.text,
                    "provenance": draft.provenance,
                    "parent_ref": draft.parent_ref,
                    "artifact_key": draft.artifact_key,
                    "point_id": pid,
                }
            )
        repo.replace_chunks(session, tenant_id, version_id, chunk_rows)
        session.commit()
        metrics["chunk_count"] = len(records)
        check_fence("chunk", {"chunk_count": len(records), "modalities": _modality_counts(records)})

        # ---- diff against predecessor + embed (cache aware) ----
        current_version = repo.get_version(session, tenant_id, version_id)
        assert current_version is not None
        predecessor_id = current_version.predecessor_version_id
        old_chunks = repo.get_version_chunks(session, tenant_id, predecessor_id) if predecessor_id else []
        old_items = [(c.content_hash, c.embedding_input_hash) for c in old_chunks]
        new_items = [(r["draft"].content_hash, r["draft"].embedding_input_hash) for r in records]
        diff_metrics = compare_multisets(old_items, new_items)
        metrics["diff"] = diff_metrics

        helper = _EmbeddingHelper(runtime, session, tenant_id)
        dense_vectors: dict[int, list[float]] = {}
        sparse_vectors: dict[int, SparseVec] = {}
        dense_reused = 0
        dense_generated = 0
        sparse_reused = 0
        sparse_generated = 0

        dense_misses: list[int] = []
        for index, record in enumerate(records):
            draft = record["draft"]
            cached = helper.get_dense(draft.modality, draft.embedding_input_hash)
            if cached is not None:
                dense_vectors[index] = cached
                dense_reused += 1
            else:
                dense_misses.append(index)
        if dense_misses:
            texts = [records[i]["draft"].embedding_input for i in dense_misses]
            encoded = _encode_batched(registry.dense, texts, settings.embedding_batch_size, code="DENSE_EMBEDDING_FAILED")
            for i, vector in zip(dense_misses, encoded, strict=False):
                dense_vectors[i] = list(map(float, vector))
                helper.put_dense(records[i]["draft"].modality, records[i]["draft"].embedding_input_hash, dense_vectors[i])
                dense_generated += 1
            session.commit()

        sparse_misses: list[int] = []
        for index, record in enumerate(records):
            draft = record["draft"]
            cached_sparse = helper.get_sparse(draft.modality, draft.embedding_input_hash)
            if cached_sparse is not None:
                sparse_vectors[index] = cached_sparse
                sparse_reused += 1
            else:
                sparse_misses.append(index)
        if sparse_misses:
            texts = [records[i]["draft"].embedding_input for i in sparse_misses]
            encoded_sparse = _encode_batched(registry.sparse, texts, settings.embedding_batch_size, code="SPARSE_EMBEDDING_FAILED")
            for i, vec in zip(sparse_misses, encoded_sparse, strict=False):
                sparse_vectors[i] = vec
                helper.put_sparse(records[i]["draft"].modality, records[i]["draft"].embedding_input_hash, vec)
                sparse_generated += 1
            session.commit()

        embed_counters = {
            "dense_reused": dense_reused,
            "dense_generated": dense_generated,
            "sparse_reused": sparse_reused,
            "sparse_generated": sparse_generated,
        }
        metrics["embeddings"] = embed_counters
        check_fence("embed", embed_counters)

        # ---- index into Qdrant (version-scoped deterministic points) ----
        publication_ts = _publication_ts(document.doc_metadata)
        pub_date = (document.doc_metadata or {}).get("publication_date")
        _transient(qdrant.delete_version, tenant_id, version_id, code="QDRANT_DELETE_FAILED")
        text_points: list[TextPoint] = []
        for index, record in enumerate(records):
            draft = record["draft"]
            dense = dense_vectors[index]
            sparse = sparse_vectors[index]
            payload: dict[str, Any] = {
                "tenant_id": str(tenant_id),
                "document_id": str(document_id),
                "version_id": str(version_id),
                "chunk_id": str(record["chunk_id"]),
                "kind": draft.modality,
                "modality": draft.modality,
                "section_path": draft.section_path,
                "page_start": draft.page_start,
                "page_end": draft.page_end,
                "content_hash": draft.content_hash,
                "model_fp": registry.dense.model_fp,
                "artifact_ref": draft.artifact_key,
            }
            if pub_date:
                payload["publication_date"] = pub_date
            if publication_ts is not None:
                payload["publication_ts"] = publication_ts
            text_points.append(
                TextPoint(
                    point_id=record["point_id"],
                    dense=dense,
                    sparse_indices=sparse.indices,
                    sparse_values=sparse.values,
                    payload=payload,
                )
            )
        batch = 128
        for start in range(0, len(text_points), batch):
            _transient(qdrant.upsert_text, text_points[start : start + batch], code="QDRANT_UPSERT_FAILED")
        session.commit()

        visual_status = "disabled"
        visual_rows: list[dict[str, Any]] = []
        visual_points: list[VisualPoint] = []
        visual_counters: dict[str, Any] = {"generated": 0, "status": "disabled"}
        if settings.visual_enabled:
            try:
                page_images = parsed.page_images
                if not page_images:
                    page_images = load_page_images(store, parsed.manifest)
                pages_manifest = [p for p in parsed.manifest.get("pages", []) if int(p["page_no"]) in page_images]
                pages_manifest.sort(key=lambda p: int(p["page_no"]))
                if pages_manifest:
                    images = [page_images[int(p["page_no"])] for p in pages_manifest]
                    try:
                        multivectors = registry.visual.encode_page_images(images)
                    except Exception as exc:  # noqa: BLE001
                        raise TransientIngestionError(
                            f"VISUAL_EMBEDDING_FAILED: {type(exc).__name__}: {str(exc)[:160]}", code="VISUAL_EMBEDDING_FAILED"
                        ) from exc
                    for page, multivector in zip(pages_manifest, multivectors, strict=False):
                        page_no = int(page["page_no"])
                        vpid = visual_point_id(tenant_id, version_id, page_no, registry.visual.model_fp)
                        visual_rows.append(
                            {
                                "id": vpid,
                                "tenant_id": tenant_id,
                                "document_id": document_id,
                                "version_id": version_id,
                                "page_no": page_no,
                                "image_key": page["key"],
                                "image_sha256": page["sha256"],
                                "dimensions": {"width": page.get("width"), "height": page.get("height")},
                                "point_id": vpid,
                                "model_fp": registry.visual.model_fp,
                            }
                        )
                        visual_points.append(
                            VisualPoint(
                                point_id=vpid,
                                multivector=multivector,
                                payload={
                                    "tenant_id": str(tenant_id),
                                    "document_id": str(document_id),
                                    "version_id": str(version_id),
                                    "page_id": str(vpid),
                                    "page_no": page_no,
                                    "image_hash": page["sha256"],
                                    "artifact_ref": page["key"],
                                    "visual_model_fp": registry.visual.model_fp,
                                    "dimensions": {"width": page.get("width"), "height": page.get("height")},
                                },
                            )
                        )
                    for start in range(0, len(visual_points), 32):
                        _transient(qdrant.upsert_visual, visual_points[start : start + 32], code="QDRANT_UPSERT_FAILED")
                    repo.replace_visual_pages(session, tenant_id, version_id, visual_rows)
                    session.commit()
                    visual_status = "ready"
                    visual_counters = {"generated": len(visual_points), "status": "ready"}
                else:
                    visual_status = "degraded"
                    visual_counters = {"generated": 0, "status": "degraded", "error": "no_page_images"}
            except TransientIngestionError as exc:
                session.rollback()
                visual_status = "degraded"
                visual_counters = {"generated": 0, "status": "degraded", "error": exc.code}
                logger.warning("visual_index_degraded", job_id=str(job_id), error=exc.code)
        metrics["visual"] = visual_counters

        # ---- manifest + verify ----
        manifest_key = keys.version_manifest_key(tenant_id, version_id)
        version_manifest = {
            "schema": "version-manifest-v1",
            "tenant_id": str(tenant_id),
            "document_id": str(document_id),
            "version_id": str(version_id),
            "version_no": manifest_version_no,
            "parser_fp": fp.parser,
            "chunker_fp": fp.chunker,
            "index_fp": fp.index,
            "dense_model_fp": registry.dense.model_fp,
            "sparse_model_fp": registry.sparse.model_fp,
            "visual_model_fp": registry.visual.model_fp,
            "expected_text_points": len(records),
            "expected_visual_points": len(visual_rows),
            "visual_status": visual_status,
            "text": [
                {
                    "chunk_id": str(r["chunk_id"]),
                    "point_id": str(r["point_id"]),
                    "content_hash": r["draft"].content_hash,
                    "embedding_input_hash": r["draft"].embedding_input_hash,
                    "modality": r["draft"].modality,
                    "ordinal": r["draft"].ordinal,
                    "artifact_key": r["draft"].artifact_key,
                }
                for r in records
            ],
            "visual_pages": [
                {
                    "page_no": row["page_no"],
                    "point_id": str(row["point_id"]),
                    "image_sha256": row["image_sha256"],
                    "image_key": row["image_key"],
                }
                for row in visual_rows
            ],
            "diff": diff_metrics,
            "counters": {
                "parse_cache_hit": parse_cache_hit,
                "embeddings": embed_counters,
                "dedup": dedup_counters,
                "visual": visual_counters,
            },
            "warnings": list(parsed.manifest.get("warnings", [])),
        }
        _transient(
            store.put_bytes,
            manifest_key,
            json.dumps(version_manifest, ensure_ascii=False).encode("utf-8"),
            "application/json",
            code="OBJECT_STORE_WRITE",
        )
        version = repo.get_version(session, tenant_id, version_id, for_update=True)
        if version is None:
            raise PermanentIngestionError("Version disappeared during indexing", code="MISSING_ENTITY")
        version.manifest_key = manifest_key
        version.expected_text_points = len(records)
        version.expected_visual_points = len(visual_rows)
        version.visual_status = visual_status
        version.status = VersionStatus.STAGED.value
        version.indexed_at = repo.utcnow()
        session.commit()
        session.commit()  # release transaction before verification
        check_fence("index", {"text_points": len(records), "visual_points": len(visual_rows), "visual_status": visual_status})

        flt = tenant_version_filter(tenant_id, [version_id])
        actual_text = _transient(qdrant.count, qdrant.text_collection, flt, code="QDRANT_VERIFY_FAILED")
        if actual_text != len(records):
            raise TransientIngestionError(
                f"Text point count mismatch: expected {len(records)}, found {actual_text}", code="MANIFEST_POINT_COUNT_MISMATCH"
            )
        if settings.visual_enabled and visual_status == "ready":
            actual_visual = _transient(qdrant.count, qdrant.visual_collection, flt, code="QDRANT_VERIFY_FAILED")
            if actual_visual != len(visual_rows):
                raise TransientIngestionError(
                    f"Visual point count mismatch: expected {len(visual_rows)}, found {actual_visual}",
                    code="MANIFEST_POINT_COUNT_MISMATCH",
                )
        check_fence("verify", {"text_points": len(records), "visual_points": len(visual_rows), "verified": True})

        # ---- activate (fenced, transactional, under document row lock) ----
        outcome = complete_activation(
            session,
            tenant_id,
            document_id,
            version_id,
            job_id,
            worker_id,
            fencing_token,
            manifest_key=manifest_key,
            expected_text_points=len(records),
            expected_visual_points=len(visual_rows),
            visual_status=visual_status,
            metrics=metrics,
        )
        return outcome

    except _Abort as abort:
        session.rollback()
        return abort.outcome
    except PermanentIngestionError as exc:
        session.rollback()
        if job_row is not None and tenant_id is not None:
            outcome = fail_job(
                session,
                tenant_id,
                job_id,
                worker_id,
                int(job_row.fencing_token),
                code=exc.code,
                retryable=False,
                retry_max=settings.celery_retry_max,
                metrics=metrics,
            )
            logger.warning("ingestion_failed", job_id=str(job_id), code=exc.code, outcome=outcome)
            return outcome
        raise
    except TransientIngestionError as exc:
        session.rollback()
        if job_row is not None and tenant_id is not None:
            outcome = fail_job(
                session,
                tenant_id,
                job_id,
                worker_id,
                int(job_row.fencing_token),
                code=exc.code,
                retryable=True,
                retry_max=settings.celery_retry_max,
                metrics=metrics,
            )
            logger.warning("ingestion_transient_error", job_id=str(job_id), code=exc.code, outcome=outcome)
            return outcome
        raise
    except Exception as exc:  # noqa: BLE001
        session.rollback()
        logger.exception("ingestion_unexpected_error", job_id=str(job_id))
        if job_row is not None and tenant_id is not None:
            outcome = fail_job(
                session,
                tenant_id,
                job_id,
                worker_id,
                int(job_row.fencing_token),
                code="INTERNAL_ERROR",
                retryable=False,
                retry_max=settings.celery_retry_max,
                metrics={**metrics, "error_type": type(exc).__name__},
            )
            return outcome
        return "failed"
    finally:
        session.close()


def _modality_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        modality = record["draft"].modality
        counts[modality] = counts.get(modality, 0) + 1
    return counts
