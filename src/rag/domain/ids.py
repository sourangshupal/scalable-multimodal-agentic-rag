from __future__ import annotations

import hashlib
import uuid
from typing import Any

from rag.config import canonical_json

NAMESPACE_CHUNK = uuid.UUID("6f2b6c0d-3f7b-5a56-9a49-7d5a0c8e4a11")
NAMESPACE_POINT = uuid.UUID("b0a0e6f2-1e42-52fa-9c3e-2f0d4b2c1a01")
NAMESPACE_EVIDENCE = uuid.UUID("3e0c1d2a-4b7f-5c68-9d11-8a2b7c6e5f43")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def uuid5(namespace: uuid.UUID, parts: Any) -> uuid.UUID:
    return uuid.uuid5(namespace, canonical_json(parts))


def chunk_id(tenant_id: uuid.UUID, version_id: uuid.UUID, modality: str, ordinal: int, chunker_fp: str) -> uuid.UUID:
    return uuid5(
        NAMESPACE_CHUNK,
        {"tenant": str(tenant_id), "version": str(version_id), "modality": modality, "ordinal": ordinal, "chunker_fp": chunker_fp},
    )


def point_id(tenant_id: uuid.UUID, version_id: uuid.UUID, chunk_id_: uuid.UUID, model_fp: str) -> uuid.UUID:
    return uuid5(
        NAMESPACE_POINT,
        {"tenant": str(tenant_id), "version": str(version_id), "chunk": str(chunk_id_), "model_fp": model_fp},
    )


def visual_point_id(tenant_id: uuid.UUID, version_id: uuid.UUID, page_no: int, model_fp: str) -> uuid.UUID:
    return uuid5(
        NAMESPACE_POINT,
        {"tenant": str(tenant_id), "version": str(version_id), "page_no": page_no, "model_fp": model_fp, "kind": "visual_page"},
    )
