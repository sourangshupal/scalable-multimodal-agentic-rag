from __future__ import annotations

import hashlib
from pathlib import Path

SUFFIX_BY_MIME = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    "text/html": ".html",
}


def suffix_for_mime(mime_type: str) -> str:
    try:
        return SUFFIX_BY_MIME[mime_type]
    except KeyError:
        raise ValueError(f"Unsupported mime type: {mime_type}") from None


def stream_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()
