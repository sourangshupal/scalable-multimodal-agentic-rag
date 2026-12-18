from __future__ import annotations

import hashlib
import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag.config import Settings
from rag.domain.errors import InvalidUploadError, UnsupportedMediaError, UploadTooLargeError

ALLOWED_EXTENSIONS: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".html": "text/html",
    ".htm": "text/html",
}

MAX_ZIP_ENTRIES = 4000
MAX_ZIP_UNCOMPRESSED = 1024 * 1024 * 1024
MAX_ZIP_RATIO = 200.0


@dataclass(frozen=True)
class ValidatedUpload:
    path: Path
    sha256: str
    size_bytes: int
    mime_type: str
    filename: str


def _sniff_pdf(path: Path, settings: Settings) -> None:
    with path.open("rb") as fh:
        head = fh.read(8)
        if not head.startswith(b"%PDF-"):
            raise InvalidUploadError("File extension is .pdf but content is not a PDF")
        fh.seek(-8, 2)
        tail = fh.read(8)
        if b"%%EOF" not in tail:
            raise InvalidUploadError("Malformed PDF: missing trailer")
    try:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(path))
        try:
            pages = len(pdf)
        finally:
            pdf.close()
    except Exception:
        raise InvalidUploadError("Malformed or unreadable PDF") from None
    if pages == 0:
        raise InvalidUploadError("PDF contains no pages")
    if pages > settings.max_pdf_pages:
        raise InvalidUploadError(
            f"PDF has {pages} pages, exceeding limit {settings.max_pdf_pages}",
            code="PDF_PAGE_LIMIT",
        )


def _sniff_zip(path: Path, ext: str) -> None:
    with path.open("rb") as fh:
        head = fh.read(4)
    if head[:2] != b"PK":
        raise InvalidUploadError(f"File extension is {ext} but content is not an OOXML archive")
    try:
        with zipfile.ZipFile(path) as zf:
            infos = zf.infolist()
            if len(infos) > MAX_ZIP_ENTRIES:
                raise InvalidUploadError("Archive contains too many entries")
            total = sum(i.file_size for i in infos)
            compressed = max(1, sum(i.compress_size for i in infos))
            if total > MAX_ZIP_UNCOMPRESSED or total / compressed > MAX_ZIP_RATIO:
                raise InvalidUploadError("Archive rejected: suspected compression bomb")
            names = {i.filename for i in infos}
            if "[Content_Types].xml" not in names:
                raise InvalidUploadError("Archive is not a valid OOXML document")
            required = "word/" if ext == ".docx" else "ppt/"
            if not any(name.startswith(required) for name in names):
                raise InvalidUploadError(f"Archive does not contain expected {required} parts")
            bad = zf.testzip()
            if bad is not None:
                raise InvalidUploadError("Archive failed integrity check")
    except zipfile.BadZipFile:
        raise InvalidUploadError("Malformed OOXML archive") from None


def _sniff_html(path: Path) -> None:
    raw = path.read_bytes()[:65536]
    if b"\x00" in raw:
        raise InvalidUploadError("HTML upload contains binary content")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    stripped = text.lstrip().lower()
    if not stripped:
        raise InvalidUploadError("HTML upload is empty")
    if not (stripped.startswith("<!doctype html") or stripped.startswith("<html") or re.search(r"<(body|h1|p|div|table)\b", stripped)):
        raise InvalidUploadError("Content does not look like HTML")


def validate_upload_path(path: Path, filename: str, mime_hint: str | None, settings: Settings) -> ValidatedUpload:
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise UnsupportedMediaError(f"Unsupported document format: {ext or 'no extension'}")
    mime_type = ALLOWED_EXTENSIONS[ext]
    size = path.stat().st_size
    if size == 0:
        raise InvalidUploadError("Uploaded file is empty")
    if size > settings.max_upload_bytes:
        raise UploadTooLargeError(f"Upload exceeds maximum size of {settings.max_upload_bytes} bytes")
    if ext == ".pdf":
        _sniff_pdf(path, settings)
    elif ext in (".docx", ".pptx"):
        _sniff_zip(path, ext)
    else:
        _sniff_html(path)
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return ValidatedUpload(path=path, sha256=digest.hexdigest(), size_bytes=size, mime_type=mime_type, filename=Path(filename).name)


async def stream_upload_to_temp(upload_file: Any, settings: Settings, tmp_dir: Path | None = None) -> Path:
    tmp_dir = tmp_dir or Path(tempfile.gettempdir())
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="rag-upload-", suffix=".bin", dir=str(tmp_dir))
    path = Path(name)
    import os

    os.close(fd)
    total = 0
    try:
        with path.open("wb") as out:
            while True:
                chunk = await upload_file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > settings.max_upload_bytes:
                    raise UploadTooLargeError(f"Upload exceeds maximum size of {settings.max_upload_bytes} bytes")
                out.write(chunk)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return path
