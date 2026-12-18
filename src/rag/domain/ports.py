from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable
from uuid import UUID

from rag.domain.models import AuthContext, Evidence, RetrievalRequest


@dataclass(frozen=True)
class SparseVec:
    indices: list[int]
    values: list[float]


@dataclass(frozen=True)
class ScoredPoint:
    point_id: UUID
    score: float
    payload: dict = field(default_factory=dict)


@runtime_checkable
class ObjectStorePort(Protocol):
    def ensure_bucket(self) -> None: ...
    def put_bytes(self, key: str, data: bytes, content_type: str | None = None) -> None: ...
    def put_file(self, key: str, path: str, content_type: str | None = None) -> None: ...
    def get_bytes(self, key: str) -> bytes: ...
    def exists(self, key: str) -> bool: ...
    def delete(self, key: str) -> None: ...
    def iter_bytes(self, key: str, chunk_size: int = 1024 * 1024) -> Iterator[bytes]: ...


@runtime_checkable
class DenseEncoder(Protocol):
    model_fp: str
    dimension: int

    def encode_documents(self, texts: list[str]) -> list[list[float]]: ...
    def encode_query(self, text: str) -> list[float]: ...


@runtime_checkable
class SparseEncoder(Protocol):
    model_fp: str

    def encode_documents(self, texts: list[str]) -> list[SparseVec]: ...
    def encode_query(self, text: str) -> SparseVec: ...


@runtime_checkable
class Reranker(Protocol):
    model_fp: str

    def rerank(self, query: str, documents: list[str]) -> list[float]: ...


@runtime_checkable
class VisualEncoder(Protocol):
    model_fp: str
    dimension: int

    def encode_page_images(self, images: list[bytes]) -> list[list[list[float]]]: ...
    def encode_query(self, query: str) -> list[list[float]]: ...


@runtime_checkable
class Retriever(Protocol):
    async def retrieve(self, request: RetrievalRequest, auth: AuthContext, budget: object) -> list[Evidence]: ...
