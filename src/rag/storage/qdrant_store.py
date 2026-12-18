from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import UUID

import redis
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchAny,
    MatchValue,
    MultiVectorComparator,
    MultiVectorConfig,
    PayloadSchemaType,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from rag.config import Settings
from rag.domain.ports import ScoredPoint


@dataclass(frozen=True)
class TextPoint:
    point_id: UUID
    dense: list[float]
    sparse_indices: list[int]
    sparse_values: list[float]
    payload: dict[str, Any]


@dataclass(frozen=True)
class VisualPoint:
    point_id: UUID
    multivector: list[list[float]]
    payload: dict[str, Any]


def tenant_version_filter(tenant_id: UUID, version_ids: list[UUID]) -> Filter:
    return Filter(
        must=[
            FieldCondition(key="tenant_id", match=MatchValue(value=str(tenant_id))),
            FieldCondition(key="version_id", match=MatchAny(any=[str(v) for v in version_ids])),
        ]
    )


class QdrantStore:
    def __init__(self, client: QdrantClient, text_collection: str, visual_collection: str, *, local: bool = False) -> None:
        self.client = client
        self.text_collection = text_collection
        self.visual_collection = visual_collection
        self.local = local

    @classmethod
    def from_settings(cls, settings: Settings) -> QdrantStore:
        if settings.qdrant_url in (":memory:", "local:"):
            return cls(QdrantClient(":memory:"), settings.text_collection, settings.visual_collection, local=True)
        client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=30)
        return cls(client, settings.text_collection, settings.visual_collection)

    def ensure_collections(self, text_dim: int, visual_dim: int | None = None) -> None:
        if not self.client.collection_exists(self.text_collection):
            self.client.create_collection(
                collection_name=self.text_collection,
                vectors_config={"dense": VectorParams(size=text_dim, distance=Distance.COSINE)},
                sparse_vectors_config={"sparse": SparseVectorParams()},
            )
        else:
            info = self.client.get_collection(self.text_collection)
            existing = info.config.params.vectors
            dim = existing["dense"].size if isinstance(existing, dict) and "dense" in existing else None
            if dim != text_dim:
                raise ValueError(
                    f"Collection {self.text_collection} dense dimension mismatch: existing={dim}, encoder={text_dim}"
                )
        self._ensure_indexes(text_fields=True, visual_fields=False)
        if visual_dim is None:
            return
        if not self.client.collection_exists(self.visual_collection):
            self.client.create_collection(
                collection_name=self.visual_collection,
                vectors_config={
                    "page": VectorParams(
                        size=visual_dim,
                        distance=Distance.COSINE,
                        multivector_config=MultiVectorConfig(comparator=MultiVectorComparator.MAX_SIM),
                    )
                },
            )
        else:
            info = self.client.get_collection(self.visual_collection)
            existing = info.config.params.vectors
            dim = existing["page"].size if isinstance(existing, dict) and "page" in existing else None
            if dim != visual_dim:
                raise ValueError(
                    f"Collection {self.visual_collection} visual dimension mismatch: existing={dim}, encoder={visual_dim}"
                )
        self._ensure_indexes(text_fields=False, visual_fields=True)

    def _ensure_indexes(self, *, text_fields: bool, visual_fields: bool) -> None:
        text_dims = {
            "tenant_id": PayloadSchemaType.KEYWORD,
            "document_id": PayloadSchemaType.KEYWORD,
            "version_id": PayloadSchemaType.KEYWORD,
            "kind": PayloadSchemaType.KEYWORD,
            "modality": PayloadSchemaType.KEYWORD,
            "publication_ts": PayloadSchemaType.INTEGER,
        }
        visual_dims = {
            "tenant_id": PayloadSchemaType.KEYWORD,
            "document_id": PayloadSchemaType.KEYWORD,
            "version_id": PayloadSchemaType.KEYWORD,
            "page_id": PayloadSchemaType.KEYWORD,
        }
        targets = []
        if text_fields:
            targets.append((self.text_collection, text_dims))
        if visual_fields:
            targets.append((self.visual_collection, visual_dims))
        for collection, fields in targets:
            for field, schema in fields.items():
                try:
                    self.client.create_payload_index(
                        collection_name=collection, field_name=field, field_schema=schema
                    )
                except Exception:
                    if not self.local:
                        raise

    def upsert_text(self, points: list[TextPoint]) -> None:
        if not points:
            return
        self.client.upsert(
            collection_name=self.text_collection,
            wait=True,
            points=[
                PointStruct(
                    id=str(p.point_id),
                    vector={
                        "dense": p.dense,
                        "sparse": SparseVector(indices=p.sparse_indices, values=p.sparse_values),
                    },
                    payload=p.payload,
                )
                for p in points
            ],
        )

    def upsert_visual(self, points: list[VisualPoint]) -> None:
        if not points:
            return
        self.client.upsert(
            collection_name=self.visual_collection,
            wait=True,
            points=[PointStruct(id=str(p.point_id), vector={"page": p.multivector}, payload=p.payload) for p in points],
        )

    def search_dense(self, vector: list[float], flt: Filter, limit: int) -> list[ScoredPoint]:
        result = self.client.query_points(
            collection_name=self.text_collection, query=vector, using="dense", query_filter=flt, limit=limit, with_payload=True
        )
        return self._map(result.points)

    def search_sparse(self, indices: list[int], values: list[float], flt: Filter, limit: int) -> list[ScoredPoint]:
        result = self.client.query_points(
            collection_name=self.text_collection,
            query=SparseVector(indices=indices, values=values),
            using="sparse",
            query_filter=flt,
            limit=limit,
            with_payload=True,
        )
        return self._map(result.points)

    def search_visual(self, multivector: list[list[float]], flt: Filter, limit: int) -> list[ScoredPoint]:
        result = self.client.query_points(
            collection_name=self.visual_collection,
            query=multivector,
            using="page",
            query_filter=flt,
            limit=limit,
            with_payload=True,
        )
        return self._map(result.points)

    def count(self, collection: str, flt: Filter) -> int:
        result = self.client.count(collection_name=collection, count_filter=flt, exact=True)
        return int(result.count)

    def delete_version(self, tenant_id: UUID, version_id: UUID) -> None:
        flt = Filter(
            must=[
                FieldCondition(key="tenant_id", match=MatchValue(value=str(tenant_id))),
                FieldCondition(key="version_id", match=MatchValue(value=str(version_id))),
            ]
        )
        for collection in (self.text_collection, self.visual_collection):
            try:
                if not self.client.collection_exists(collection):
                    continue
                self.client.delete(collection_name=collection, points_selector=FilterSelector(filter=flt))
            except Exception:
                if not self.local:
                    raise

    def health(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False

    @staticmethod
    def _map(points: list[Any]) -> list[ScoredPoint]:
        out: list[ScoredPoint] = []
        for p in points:
            out.append(ScoredPoint(point_id=UUID(str(p.id)), score=float(p.score), payload=dict(p.payload or {})))
        return out


def ping_redis(url: str) -> bool:
    try:
        client = redis.Redis.from_url(url, socket_connect_timeout=2, socket_timeout=2)
        return bool(client.ping())
    finally:
        try:
            client.close()
        except Exception:
            pass
