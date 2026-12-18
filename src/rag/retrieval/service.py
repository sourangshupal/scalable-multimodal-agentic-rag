from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from rag.config import Settings
from rag.domain.errors import ForbiddenError, NotFoundError, UnavailableError
from rag.domain.ids import NAMESPACE_EVIDENCE, uuid5
from rag.domain.models import AuthContext, BoundingBox, Evidence
from rag.domain.ports import ScoredPoint
from rag.retrieval.filters import build_qdrant_filter, filter_snapshot_refs
from rag.retrieval.fusion import rrf_fuse
from rag.retrieval.table import TableOperationResult, query_table, table_evidence_text
from rag.runtime import Runtime
from rag.security import grants
from rag.security.grants import VersionRef
from rag.storage import repositories as repo
from rag.storage.tables import Chunk, VisualPage

VALID_ORIGINS = {"TOPLEFT", "BOTTOMLEFT"}
VALID_UNITS = {"pixels", "pdf_points"}


@dataclass
class Snapshot:
    snapshot_id: UUID
    refs: list[VersionRef] = field(default_factory=list)

    @property
    def version_ids(self) -> list[UUID]:
        return [ref.version_id for ref in self.refs]

    @property
    def by_version(self) -> dict[UUID, VersionRef]:
        return {ref.version_id: ref for ref in self.refs}

    def filter_by_versions(self, version_ids: set[UUID]) -> Snapshot:
        return Snapshot(self.snapshot_id, [ref for ref in self.refs if ref.version_id in version_ids])


def _pages_from_provenance(provenance: dict[str, Any] | None, page_start: int | None, page_end: int | None) -> list[int]:
    bboxes = (provenance or {}).get("bboxes") or []
    pages = sorted({int(box["page"]) for box in bboxes if box.get("page") is not None})
    if pages:
        return pages
    if page_start is not None and page_end is not None:
        return list(range(page_start, page_end + 1))
    if page_start is not None:
        return [page_start]
    return []


def _bboxes_from_provenance(provenance: dict[str, Any] | None) -> list[BoundingBox]:
    out: list[BoundingBox] = []
    for box in (provenance or {}).get("bboxes") or []:
        try:
            origin: Any = str(box.get("origin", "BOTTOMLEFT")).upper()
            units: Any = str(box.get("units", "pdf_points")).lower()
            out.append(
                BoundingBox(
                    left=float(box["left"]),
                    top=float(box["top"]),
                    right=float(box["right"]),
                    bottom=float(box["bottom"]),
                    origin=origin if origin in VALID_ORIGINS else "BOTTOMLEFT",
                    units=units if units in VALID_UNITS else "pdf_points",
                    page=int(box["page"]) if box.get("page") is not None else None,
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return out


def chunk_evidence(chunk: Chunk, ref: VersionRef, tool: str, rank: int | None = None, score: float | None = None) -> Evidence:
    kind = chunk.modality if chunk.modality in ("text", "table", "figure") else "text"
    provenance = chunk.provenance or {}
    return Evidence(
        evidence_id=chunk.id,
        tenant_id=chunk.tenant_id,
        document_id=chunk.document_id,
        version_id=chunk.version_id,
        kind=kind,  # type: ignore[arg-type]
        title=ref.document_title,
        page_numbers=_pages_from_provenance(provenance, chunk.page_start, chunk.page_end),
        section_path=list(chunk.section_path or []),
        source_item_refs=list(provenance.get("source_item_refs") or []),
        bbox=_bboxes_from_provenance(provenance),
        text=chunk.text,
        artifact_id=chunk.artifact_key,
        retrieval_tool=tool,
        rank=rank,
        score=score,
        source_uri=ref.source_uri,
    )


def visual_page_evidence(page: VisualPage, ref: VersionRef, tool: str, rank: int | None = None, score: float | None = None) -> Evidence:
    return Evidence(
        evidence_id=page.point_id,
        tenant_id=page.tenant_id,
        document_id=page.document_id,
        version_id=page.version_id,
        kind="visual_page",
        title=ref.document_title,
        page_numbers=[page.page_no],
        section_path=[],
        source_item_refs=[],
        bbox=[],
        text=None,
        artifact_id=page.image_key,
        retrieval_tool=tool,
        rank=rank,
        score=score,
        source_uri=ref.source_uri,
    )


class RetrievalService:
    def __init__(self, runtime: Runtime) -> None:
        self.runtime = runtime
        self.settings: Settings = runtime.settings
        self.registry = runtime.registry
        self.qdrant = runtime.qdrant
        self.store = runtime.store

    # --- snapshot resolution ---

    def resolve_snapshot(
        self,
        session: Session,
        auth: AuthContext,
        *,
        document_ids: list[UUID] | None = None,
        historical_version_ids: list[UUID] | None = None,
        date_from: date | datetime | str | None = None,
        date_to: date | datetime | str | None = None,
    ) -> Snapshot:
        if historical_version_ids:
            refs = grants.authorized_historical_versions(session, auth, historical_version_ids)
        else:
            refs = grants.authorized_active_versions(session, auth, document_ids)
        refs = filter_snapshot_refs(refs, document_ids=document_ids, date_from=date_from, date_to=date_to)
        return Snapshot(snapshot_id=uuid4(), refs=refs)

    def _revalidate(self, session: Session, auth: AuthContext, snapshot: Snapshot, evidences: list[Evidence]) -> list[Evidence]:
        if not evidences:
            return []
        authorized = grants.authorize_version_ids(session, auth, {e.version_id for e in evidences})
        snapshot_versions = set(snapshot.version_ids)
        out = []
        for evidence in evidences:
            if evidence.version_id in authorized and evidence.version_id in snapshot_versions:
                out.append(evidence)
        return out

    # --- dense / sparse / hybrid ---

    def _qdrant_versions(self, snapshot: Snapshot, document_ids: list[UUID] | None, date_from, date_to) -> list[VersionRef]:
        return filter_snapshot_refs(snapshot.refs, document_ids=document_ids, date_from=date_from, date_to=date_to)

    def dense_search(
        self,
        session: Session,
        auth: AuthContext,
        snapshot: Snapshot,
        query: str,
        *,
        limit: int | None = None,
        document_ids: list[UUID] | None = None,
        date_from=None,
        date_to=None,
        section: str | None = None,
    ) -> list[Evidence]:
        refs = self._qdrant_versions(snapshot, document_ids, date_from, date_to)
        if not refs:
            return []
        depth = limit or self.settings.retrieval_candidate_depth
        flt = build_qdrant_filter(
            auth.tenant_id,
            [ref.version_id for ref in refs],
            document_ids=document_ids,
            date_from=date_from,
            date_to=date_to,
        )
        query_vector = self.registry.dense.encode_query(query)
        hits = self.qdrant.search_dense(query_vector, flt, depth)
        evidences = self._map_text_hits(session, auth, snapshot, hits, "search_documents_dense")
        return self._apply_section_filter(evidences, section)

    def sparse_search(
        self,
        session: Session,
        auth: AuthContext,
        snapshot: Snapshot,
        query: str,
        *,
        limit: int | None = None,
        document_ids: list[UUID] | None = None,
        date_from=None,
        date_to=None,
        section: str | None = None,
    ) -> list[Evidence]:
        refs = self._qdrant_versions(snapshot, document_ids, date_from, date_to)
        if not refs:
            return []
        depth = limit or self.settings.retrieval_candidate_depth
        flt = build_qdrant_filter(
            auth.tenant_id,
            [ref.version_id for ref in refs],
            document_ids=document_ids,
            date_from=date_from,
            date_to=date_to,
        )
        sparse = self.registry.sparse.encode_query(query)
        hits = self.qdrant.search_sparse(sparse.indices, sparse.values, flt, depth)
        evidences = self._map_text_hits(session, auth, snapshot, hits, "search_documents_sparse")
        return self._apply_section_filter(evidences, section)

    def hybrid_search(
        self,
        session: Session,
        auth: AuthContext,
        snapshot: Snapshot,
        query: str,
        *,
        limit: int | None = None,
        document_ids: list[UUID] | None = None,
        date_from=None,
        date_to=None,
        section: str | None = None,
        k: int = 60,
    ) -> list[Evidence]:
        refs = self._qdrant_versions(snapshot, document_ids, date_from, date_to)
        if not refs:
            return []
        depth = self.settings.retrieval_candidate_depth
        flt = build_qdrant_filter(
            auth.tenant_id,
            [ref.version_id for ref in refs],
            document_ids=document_ids,
            date_from=date_from,
            date_to=date_to,
        )
        dense_vec = self.registry.dense.encode_query(query)
        dense_hits = self.qdrant.search_dense(dense_vec, flt, depth)
        sparse_vec = self.registry.sparse.encode_query(query)
        sparse_hits = self.qdrant.search_sparse(sparse_vec.indices, sparse_vec.values, flt, depth)
        fused = rrf_fuse(
            [[hit.point_id for hit in dense_hits], [hit.point_id for hit in sparse_hits]],
            k=k,
        )
        combined: dict[UUID, ScoredPoint] = {}
        for hit in dense_hits + sparse_hits:
            combined.setdefault(hit.point_id, hit)
        take = limit or depth
        selected = [(point_id, score) for point_id, score in fused if point_id in combined][:take]
        if not selected:
            return []
        chunks = repo.get_chunks_by_point_ids_tenant(session, auth.tenant_id, [pid for pid, _ in selected])
        by_point = {chunk.point_id: chunk for chunk in chunks}
        by_version = snapshot.by_version
        evidences: list[Evidence] = []
        for rank, (point_id, score) in enumerate(selected, start=1):
            chunk = by_point.get(point_id)
            if chunk is None:
                continue
            ref = by_version.get(chunk.version_id)
            if ref is None:
                continue
            evidences.append(chunk_evidence(chunk, ref, "search_documents", rank, float(score)))
        evidences = self._revalidate(session, auth, snapshot, evidences)
        return self._apply_section_filter(evidences, section)

    def _map_text_hits(
        self, session: Session, auth: AuthContext, snapshot: Snapshot, hits: list[ScoredPoint], tool: str
    ) -> list[Evidence]:
        if not hits:
            return []
        chunks = repo.get_chunks_by_point_ids_tenant(session, auth.tenant_id, [hit.point_id for hit in hits])
        by_point = {chunk.point_id: chunk for chunk in chunks}
        by_version = snapshot.by_version
        evidences: list[Evidence] = []
        for rank, hit in enumerate(hits, start=1):
            chunk = by_point.get(hit.point_id)
            if chunk is None:
                continue
            ref = by_version.get(chunk.version_id)
            if ref is None:
                continue
            evidences.append(chunk_evidence(chunk, ref, tool, rank, hit.score))
        return self._revalidate(session, auth, snapshot, evidences)

    @staticmethod
    def _apply_section_filter(evidences: list[Evidence], section: str | None) -> list[Evidence]:
        if not section:
            return evidences
        needle = section.strip().lower()
        filtered = []
        for evidence in evidences:
            path = " > ".join(evidence.section_path).lower()
            if needle in path:
                filtered.append(evidence)
        return filtered

    # --- visual ---

    def visual_search(
        self,
        session: Session,
        auth: AuthContext,
        snapshot: Snapshot,
        query: str,
        *,
        limit: int = 5,
        document_ids: list[UUID] | None = None,
        date_from=None,
        date_to=None,
    ) -> list[Evidence]:
        if not self.settings.visual_enabled:
            raise UnavailableError("Visual retrieval is disabled", code="VISUAL_DISABLED")
        refs = self._qdrant_versions(snapshot, document_ids, date_from, date_to)
        if not refs:
            return []
        flt = build_qdrant_filter(
            auth.tenant_id,
            [ref.version_id for ref in refs],
            document_ids=document_ids,
            date_from=date_from,
            date_to=date_to,
        )
        query_vectors = self.registry.visual.encode_query(query)
        hits = self.qdrant.search_visual(query_vectors, flt, limit)
        if not hits:
            return []
        pages = repo.get_visual_pages_by_point_ids_tenant(session, auth.tenant_id, [hit.point_id for hit in hits])
        by_point = {page.point_id: page for page in pages}
        by_version = snapshot.by_version
        evidences: list[Evidence] = []
        for rank, hit in enumerate(hits, start=1):
            page = by_point.get(hit.point_id)
            if page is None:
                continue
            ref = by_version.get(page.version_id)
            if ref is None:
                continue
            evidences.append(visual_page_evidence(page, ref, "search_visual_content", rank, hit.score))
        return self._revalidate(session, auth, snapshot, evidences)

    # --- rerank / parent / advanced ---

    def rerank_evidence(self, query: str, evidences: list[Evidence], top_k: int) -> tuple[list[Evidence], bool]:
        if not evidences:
            return [], False
        texts = [
            f"{evidence.title or ''} {' '.join(evidence.section_path or [])} {evidence.text or ''}"
            for evidence in evidences
        ]
        try:
            scores = self.registry.reranker.rerank(query, texts)
            if len(scores) != len(evidences):
                raise ValueError("Reranker returned a mismatched score count")
        except Exception:  # noqa: BLE001 - fallback to fused ranking, marked degraded
            return _renumber(evidences[:top_k]), True
        order = sorted(range(len(evidences)), key=lambda i: (-float(scores[i]), i))
        reranked = []
        for new_rank, index in enumerate(order[:top_k], start=1):
            reranked.append(evidences[index].model_copy(update={"score": float(scores[index]), "rank": new_rank}))
        return reranked, False

    def expand_parent(
        self,
        session: Session,
        auth: AuthContext,
        snapshot: Snapshot,
        evidence: Evidence,
        *,
        max_tokens: int | None = None,
    ) -> Evidence:
        if evidence.kind not in ("text", "table", "figure"):
            return evidence
        chunk = repo.get_chunk_by_id_tenant(session, auth.tenant_id, evidence.evidence_id)
        if chunk is None or chunk.version_id not in snapshot.version_ids:
            return evidence
        parent_ref = chunk.parent_ref or ""
        siblings = repo.get_section_chunks(session, auth.tenant_id, chunk.version_id, parent_ref)
        if not siblings:
            return evidence
        budget_chars = max(200, (max_tokens or self.settings.parent_max_tokens) * 4)
        ordered = sorted(siblings, key=lambda c: c.ordinal)
        selected_index = next((i for i, c in enumerate(ordered) if c.id == chunk.id), 0)
        chosen: dict[int, Chunk] = {selected_index: ordered[selected_index]}
        used = len(ordered[selected_index].text or "")
        distance = 1
        while used < budget_chars and (selected_index - distance >= 0 or selected_index + distance < len(ordered)):
            for neighbor in (selected_index - distance, selected_index + distance):
                if 0 <= neighbor < len(ordered) and neighbor not in chosen and used < budget_chars:
                    chosen[neighbor] = ordered[neighbor]
                    used += len(ordered[neighbor].text or "")
            distance += 1
        parts = []
        header = " > ".join(chunk.section_path or [])
        if header:
            parts.append(header)
        refs: list[str] = []
        pages: set[int] = set()
        boxes: list[BoundingBox] = []
        for index in sorted(chosen):
            sibling = chosen[index]
            parts.append(sibling.text)
            prov = sibling.provenance or {}
            refs.extend(prov.get("source_item_refs") or [])
            boxes.extend(_bboxes_from_provenance(prov))
            pages.update(_pages_from_provenance(prov, sibling.page_start, sibling.page_end))
        text = "\n\n".join(parts)
        return evidence.model_copy(
            update={
                "text": text,
                "source_item_refs": list(dict.fromkeys(evidence.source_item_refs + refs)),
                "page_numbers": sorted(set(evidence.page_numbers) | pages),
                "bbox": boxes or evidence.bbox,
            }
        )

    def full_text_search(
        self,
        session: Session,
        auth: AuthContext,
        snapshot: Snapshot,
        query: str,
        *,
        limit: int | None = None,
        document_ids: list[UUID] | None = None,
        date_from=None,
        date_to=None,
        section: str | None = None,
        expand_parents: bool = True,
        rerank: bool = True,
    ) -> tuple[list[Evidence], dict[str, Any]]:
        top_k = limit or self.settings.rerank_top_k
        evidences = self.hybrid_search(
            session,
            auth,
            snapshot,
            query,
            limit=self.settings.retrieval_candidate_depth,
            document_ids=document_ids,
            date_from=date_from,
            date_to=date_to,
            section=section,
        )
        meta: dict[str, Any] = {"candidates": len(evidences), "degraded_rerank": False}
        if rerank:
            evidences, degraded = self.rerank_evidence(query, evidences, top_k)
            meta["degraded_rerank"] = degraded
        else:
            evidences = _renumber(evidences[:top_k])
        if expand_parents:
            expanded = []
            for index, evidence in enumerate(evidences):
                if index < 2:
                    expanded.append(self.expand_parent(session, auth, snapshot, evidence))
                else:
                    expanded.append(evidence)
            evidences = expanded
        evidences, truncated = _apply_context_budget(evidences, self.settings.context_token_budget)
        meta["truncated_by_budget"] = truncated
        return evidences, meta

    # --- metadata ---

    def metadata_search(
        self,
        session: Session,
        auth: AuthContext,
        snapshot: Snapshot,
        *,
        title_contains: str | None = None,
        mime_type: str | None = None,
        document_ids: list[UUID] | None = None,
        date_from=None,
        date_to=None,
        limit: int = 10,
    ) -> list[Evidence]:
        refs = filter_snapshot_refs(snapshot.refs, document_ids=document_ids, date_from=date_from, date_to=date_to)
        docs = {
            doc.id: doc
            for doc in repo.list_documents_by_ids(session, auth.tenant_id, {ref.document_id for ref in refs})
        }
        evidences: list[Evidence] = []
        for ref in refs:
            if title_contains and title_contains.strip().lower() not in ref.document_title.lower():
                continue
            if mime_type and ref.mime_type != mime_type:
                continue
            doc = docs.get(ref.document_id)
            meta = (doc.doc_metadata if doc is not None else {}) or {}
            evidence_id = uuid5(
                NAMESPACE_EVIDENCE,
                {"kind": "metadata", "document_id": str(ref.document_id), "version_id": str(ref.version_id)},
            )
            text = (
                f"Document: {ref.document_title}; source_key: {ref.source_key}; version_no: {ref.version_no}; "
                f"mime_type: {ref.mime_type}; publication_date: {meta.get('publication_date')}; "
                f"metadata: {json.dumps(meta, ensure_ascii=False, default=str)}"
            )
            evidences.append(
                Evidence(
                    evidence_id=evidence_id,
                    tenant_id=auth.tenant_id,
                    document_id=ref.document_id,
                    version_id=ref.version_id,
                    kind="metadata",
                    title=ref.document_title,
                    page_numbers=[],
                    section_path=[],
                    source_item_refs=[],
                    bbox=[],
                    text=text,
                    artifact_id=None,
                    retrieval_tool="search_document_metadata",
                    rank=len(evidences) + 1,
                    score=None,
                    source_uri=ref.source_uri,
                )
            )
            if len(evidences) >= limit:
                break
        return self._revalidate(session, auth, snapshot, evidences)

    # --- parent section tool ---

    def parent_section(
        self, session: Session, auth: AuthContext, snapshot: Snapshot, evidence_id: UUID, max_tokens: int | None = None
    ) -> Evidence:
        chunk = repo.get_chunk_by_id_tenant(session, auth.tenant_id, evidence_id)
        if chunk is None or chunk.version_id not in snapshot.version_ids:
            raise NotFoundError("Evidence not found in the authorized snapshot")
        ref = snapshot.by_version.get(chunk.version_id)
        if ref is None:
            raise NotFoundError("Evidence not found in the authorized snapshot")
        evidence = chunk_evidence(chunk, ref, "retrieve_parent_section")
        evidence = self.expand_parent(session, auth, snapshot, evidence, max_tokens=max_tokens)
        revalidated = self._revalidate(session, auth, snapshot, [evidence])
        if not revalidated:
            raise NotFoundError("Evidence is no longer authorized")
        return revalidated[0]

    # --- structured table ---

    def structured_query(
        self, session: Session, auth: AuthContext, snapshot: Snapshot, **kwargs: Any
    ) -> tuple[Evidence, TableOperationResult]:
        result = query_table(
            session,
            auth,
            self.store,
            allowed_versions=set(snapshot.version_ids),
            **kwargs,
        )
        chunk = None
        if kwargs.get("table_evidence_id"):
            chunk = repo.get_chunk_by_id_tenant(session, auth.tenant_id, kwargs["table_evidence_id"])
        elif kwargs.get("table_ref"):
            from sqlalchemy import select

            from rag.storage.tables import Chunk as ChunkTable

            chunk = session.scalar(
                select(ChunkTable).where(
                    ChunkTable.tenant_id == auth.tenant_id, ChunkTable.artifact_key == kwargs["table_ref"]
                ).limit(1)
            )
        if chunk is None:
            raise NotFoundError("Table evidence not found in the authorized snapshot")
        ref = snapshot.by_version.get(chunk.version_id)
        if ref is None:
            raise ForbiddenError("Table is not part of the authorized snapshot")
        evidence = chunk_evidence(chunk, ref, "query_structured_data")
        prov = chunk.provenance or {}
        evidence = evidence.model_copy(
            update={
                "kind": "table",
                "text": table_evidence_text(result),
                "section_path": list(chunk.section_path or []),
                "page_numbers": _pages_from_provenance(prov, chunk.page_start, chunk.page_end),
            }
        )
        revalidated = self._revalidate(session, auth, snapshot, [evidence])
        if not revalidated:
            raise ForbiddenError("Evidence is no longer authorized")
        return revalidated[0], result

    # --- version compare ---

    def compare_versions(
        self, session: Session, auth: AuthContext, snapshot: Snapshot, document_id: UUID, version_a: UUID, version_b: UUID
    ) -> tuple[Evidence, dict[str, Any]]:
        allowed = set(snapshot.version_ids)
        if version_a not in allowed or version_b not in allowed:
            raise ForbiddenError("Both versions must be part of the authorized snapshot")
        document = grants.authorize_document(session, auth, document_id)
        if document is None:
            raise NotFoundError("Document not found")
        from rag.ingestion.service import version_diff

        diff = version_diff(session, auth, document_id, version_b, version_a)
        added_hashes = {item["content_hash"] for item in diff["added_chunks"]}
        chunk_v_b = repo.get_version_chunks(session, auth.tenant_id, version_b)
        chunk_v_a = repo.get_version_chunks(session, auth.tenant_id, version_a)
        added_texts = [c.text[:280] for c in chunk_v_b if c.content_hash in added_hashes][:3]
        removed_hashes = {item["content_hash"] for item in diff["removed_chunks"]}
        removed_texts = [c.text[:280] for c in chunk_v_a if c.content_hash in removed_hashes][:3]
        counts = diff["counts"]
        summary = (
            f"Version comparison {version_a} -> {version_b}: added {counts['added']} chunks, removed {counts['removed']}, "
            f"reused embedding inputs {counts['reused_embedding_inputs']}."
        )
        if added_texts:
            summary += " Added excerpts: " + " | ".join(added_texts)
        if removed_texts:
            summary += " Removed excerpts: " + " | ".join(removed_texts)
        evidence_id = uuid5(
            NAMESPACE_EVIDENCE,
            {"kind": "metadata", "compare": [str(document_id), str(version_a), str(version_b)]},
        )
        evidence = Evidence(
            evidence_id=evidence_id,
            tenant_id=auth.tenant_id,
            document_id=document_id,
            version_id=version_b,
            kind="metadata",
            title=document.title,
            page_numbers=[],
            section_path=[],
            source_item_refs=[],
            bbox=[],
            text=summary,
            artifact_id=None,
            retrieval_tool="compare_document_versions",
            rank=1,
            score=None,
            source_uri=(document.doc_metadata or {}).get("source_uri"),
        )
        revalidated = self._revalidate(session, auth, snapshot, [evidence])
        if not revalidated:
            raise ForbiddenError("Evidence is no longer authorized")
        return revalidated[0], diff


def _renumber(evidences: list[Evidence]) -> list[Evidence]:
    return [evidence.model_copy(update={"rank": index}) for index, evidence in enumerate(evidences, start=1)]


def estimate_tokens(text: str | None) -> int:
    if not text:
        return 0
    return max(1, len(text) // 4)


def _apply_context_budget(evidences: list[Evidence], budget: int) -> tuple[list[Evidence], bool]:
    kept: list[Evidence] = []
    used = 0
    truncated = False
    for evidence in evidences:
        cost = estimate_tokens(evidence.text)
        if kept and used + cost > budget:
            truncated = True
            break
        kept.append(evidence)
        used += cost
    return kept, truncated
