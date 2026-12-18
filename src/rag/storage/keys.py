from __future__ import annotations

import re
from uuid import UUID


def _safe_ref(item_ref: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", item_ref.lstrip("#").replace("/", "_"))


def blob_key(tenant_id: UUID, sha256: str) -> str:
    return f"tenants/{tenant_id}/blobs/{sha256}/source"


def parse_prefix(tenant_id: UUID, sha256: str, parser_fp: str) -> str:
    return f"tenants/{tenant_id}/parse/{sha256}/{parser_fp}"


def docling_json_key(tenant_id: UUID, sha256: str, parser_fp: str) -> str:
    return f"{parse_prefix(tenant_id, sha256, parser_fp)}/document.json"


def normalized_text_key(tenant_id: UUID, sha256: str, parser_fp: str) -> str:
    return f"{parse_prefix(tenant_id, sha256, parser_fp)}/normalized.txt"


def parse_manifest_key(tenant_id: UUID, sha256: str, parser_fp: str) -> str:
    return f"{parse_prefix(tenant_id, sha256, parser_fp)}/manifest.json"


def page_image_key(tenant_id: UUID, sha256: str, parser_fp: str, page_no: int) -> str:
    return f"{parse_prefix(tenant_id, sha256, parser_fp)}/pages/{page_no}.png"


def table_key(tenant_id: UUID, sha256: str, parser_fp: str, item_ref: str) -> str:
    return f"{parse_prefix(tenant_id, sha256, parser_fp)}/tables/{_safe_ref(item_ref)}.json"


def figure_key(tenant_id: UUID, sha256: str, parser_fp: str, item_ref: str) -> str:
    return f"{parse_prefix(tenant_id, sha256, parser_fp)}/figures/{_safe_ref(item_ref)}.png"


def version_manifest_key(tenant_id: UUID, version_id: UUID) -> str:
    return f"tenants/{tenant_id}/versions/{version_id}/manifest.json"


def embedding_key(tenant_id: UUID, model_fp: str, modality: str, input_hash: str) -> str:
    return f"tenants/{tenant_id}/embeddings/{model_fp}/{modality}/{input_hash}.bin"


def tenant_prefix(tenant_id: UUID) -> str:
    return f"tenants/{tenant_id}/"
