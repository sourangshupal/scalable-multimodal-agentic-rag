from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag.config import Settings, canonical_hash
from rag.domain.errors import PermanentIngestionError
from rag.ingestion.fingerprint import suffix_for_mime

MIME_TO_INPUT_FORMAT = {
    "application/pdf": "PDF",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "DOCX",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": "PPTX",
    "text/html": "HTML",
}


@dataclass
class ParsedDocument:
    docling_json: dict[str, Any]
    normalized_text: str
    manifest: dict[str, Any]
    table_payloads: dict[str, dict[str, Any]] = field(default_factory=dict)
    figure_payloads: dict[str, dict[str, Any]] = field(default_factory=dict)
    page_images: dict[int, bytes] = field(default_factory=dict)
    figure_images: dict[str, bytes] = field(default_factory=dict)


def _bbox_dict(bbox: Any) -> dict[str, Any] | None:
    if bbox is None:
        return None
    origin = getattr(bbox, "coord_origin", None)
    origin_value = origin.value if origin is not None and hasattr(origin, "value") else str(origin)
    return {
        "left": float(bbox.l),
        "top": float(bbox.t),
        "right": float(bbox.r),
        "bottom": float(bbox.b),
        "origin": origin_value,
        "units": "pdf_points",
    }


def _page_numbers(item: Any) -> list[int]:
    pages = set()
    for prov in getattr(item, "prov", []) or []:
        page_no = getattr(prov, "page_no", None)
        if page_no is not None:
            pages.add(int(page_no))
    return sorted(pages)


def _caption_texts(item: Any, doc: Any) -> list[str]:
    try:
        text = item.caption_text(doc)
    except Exception:
        text = ""
    if not text:
        return []
    return [text]


def _png_bytes_from_pil(image: Any) -> tuple[bytes, int, int]:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    width, height = image.size
    return buffer.getvalue(), int(width), int(height)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_document(source_path: Path, mime_type: str, settings: Settings, source_sha256: str, parser_fp: str) -> ParsedDocument:
    try:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption
    except ImportError as exc:
        raise PermanentIngestionError("Docling is not available in this environment", code="PARSER_UNAVAILABLE") from exc

    suffix = suffix_for_mime(mime_type)
    if source_path.suffix.lower() != suffix:
        raise PermanentIngestionError("Source file suffix does not match declared mime type", code="PARSE_FAILED")

    format_name = MIME_TO_INPUT_FORMAT.get(mime_type)
    if format_name is None:
        raise PermanentIngestionError(f"Unsupported mime type: {mime_type}", code="UNSUPPORTED_FORMAT")
    input_format = getattr(InputFormat, format_name)

    try:
        if format_name == "PDF":
            options = PdfPipelineOptions(
                do_ocr=settings.ocr_enabled,
                do_table_structure=True,
                generate_page_images=True,
                generate_picture_images=True,
                images_scale=settings.render_scale,
            )
            converter = DocumentConverter(format_options={input_format: PdfFormatOption(pipeline_options=options)})
        else:
            converter = DocumentConverter(allowed_formats=[input_format])
        result = converter.convert(source_path)
    except Exception as exc:
        raise PermanentIngestionError(f"Document parsing failed: {type(exc).__name__}: {str(exc)[:200]}", code="PARSE_FAILED") from exc

    doc = result.document
    page_count = len(doc.pages)
    if page_count > settings.max_pdf_pages:
        raise PermanentIngestionError(
            f"Document has {page_count} pages, exceeding limit {settings.max_pdf_pages}", code="PDF_PAGE_LIMIT"
        )

    warnings: list[str] = []
    pages_manifest: list[dict[str, Any]] = []
    page_images: dict[int, bytes] = {}
    for page_no in sorted(doc.pages):
        page = doc.pages[page_no]
        image_ref = getattr(page, "image", None)
        if image_ref is None or getattr(image_ref, "pil_image", None) is None:
            warnings.append(f"Page {page_no}: no rendered page image available")
            continue
        png, width, height = _png_bytes_from_pil(image_ref.pil_image)
        page_images[int(page_no)] = png
        pages_manifest.append(
            {
                "page_no": int(page_no),
                "sha256": _sha256(png),
                "width": width,
                "height": height,
            }
        )
    if not page_images:
        warnings.append("No page images were rendered for this document")

    tables_manifest: list[dict[str, Any]] = []
    table_payloads: dict[str, dict[str, Any]] = {}
    for table in doc.tables:
        item_ref = str(table.self_ref)
        grid = [[cell.text for cell in row] for row in table.data.grid]
        cells = []
        for row in table.data.grid:
            row_cells = []
            for cell in row:
                row_cells.append(
                    {
                        "text": cell.text,
                        "column_header": bool(getattr(cell, "column_header", False)),
                        "row_header": bool(getattr(cell, "row_header", False)),
                        "col_span": int(getattr(cell, "col_span", 1) or 1),
                        "row_span": int(getattr(cell, "row_span", 1) or 1),
                        "bbox": _bbox_dict(getattr(cell, "bbox", None)),
                    }
                )
            cells.append(row_cells)
        payload = {
            "item_ref": item_ref,
            "label": str(getattr(table, "label", "table")),
            "num_rows": int(table.data.num_rows),
            "num_cols": int(table.data.num_cols),
            "grid": grid,
            "cells": cells,
            "captions": _caption_texts(table, doc),
            "page_numbers": _page_numbers(table),
        }
        digest = canonical_hash(payload)
        table_payloads[item_ref] = payload
        tables_manifest.append(
            {
                "item_ref": item_ref,
                "sha256": digest,
                "page_numbers": payload["page_numbers"],
                "captions": payload["captions"],
            }
        )

    figures_manifest: list[dict[str, Any]] = []
    figure_payloads: dict[str, dict[str, Any]] = {}
    figure_images: dict[str, bytes] = {}
    for picture in doc.pictures:
        item_ref = str(picture.self_ref)
        caption_texts = _caption_texts(picture, doc)
        has_image = False
        image_ref = getattr(picture, "image", None)
        if image_ref is not None and getattr(image_ref, "pil_image", None) is not None:
            png, width, height = _png_bytes_from_pil(image_ref.pil_image)
            figure_images[item_ref] = png
            has_image = True
            payload = {
                "item_ref": item_ref,
                "label": str(getattr(picture, "label", "picture")),
                "captions": caption_texts,
                "page_numbers": _page_numbers(picture),
                "width": width,
                "height": height,
                "image_sha256": _sha256(png),
            }
        else:
            payload = {
                "item_ref": item_ref,
                "label": str(getattr(picture, "label", "picture")),
                "captions": caption_texts,
                "page_numbers": _page_numbers(picture),
                "width": None,
                "height": None,
                "image_sha256": None,
            }
        figure_payloads[item_ref] = payload
        figures_manifest.append(
            {
                "item_ref": item_ref,
                "sha256": canonical_hash(payload),
                "page_numbers": payload["page_numbers"],
                "captions": caption_texts,
                "has_image": has_image,
            }
        )

    exported = doc.export_to_dict()
    if hasattr(doc, "export_to_text"):
        normalized_text = doc.export_to_text()
    else:
        normalized_text = doc.export_to_markdown()
    if not normalized_text.strip():
        warnings.append("No extractable text layer found" + ("" if settings.ocr_enabled else " (OCR disabled)"))

    manifest = {
        "schema": "parse-manifest-v1",
        "parser_fp": parser_fp,
        "source_sha256": source_sha256,
        "mime_type": mime_type,
        "page_count": page_count,
        "pages": pages_manifest,
        "tables": tables_manifest,
        "figures": figures_manifest,
        "warnings": warnings,
    }
    return ParsedDocument(
        docling_json=exported,
        normalized_text=normalized_text,
        manifest=manifest,
        table_payloads=table_payloads,
        figure_payloads=figure_payloads,
        page_images=page_images,
        figure_images=figure_images,
    )


def _enrich_manifest_with_keys(tenant_id, sha256, parser_fp, parsed: ParsedDocument) -> None:
    from rag.storage import keys

    for page in parsed.manifest["pages"]:
        page["key"] = keys.page_image_key(tenant_id, sha256, parser_fp, page["page_no"])
    for table in parsed.manifest["tables"]:
        table["key"] = keys.table_key(tenant_id, sha256, parser_fp, table["item_ref"])
    for fig in parsed.manifest["figures"]:
        fig["key"] = keys.figure_key(tenant_id, sha256, parser_fp, fig["item_ref"])


def persist_parse_artifacts(store, tenant_id, sha256: str, parser_fp: str, parsed: ParsedDocument) -> dict[str, str]:
    from rag.storage import keys

    _enrich_manifest_with_keys(tenant_id, sha256, parser_fp, parsed)
    docling_key = keys.docling_json_key(tenant_id, sha256, parser_fp)
    normalized_key = keys.normalized_text_key(tenant_id, sha256, parser_fp)
    manifest_key = keys.parse_manifest_key(tenant_id, sha256, parser_fp)
    store.put_bytes(docling_key, json.dumps(parsed.docling_json, ensure_ascii=False).encode("utf-8"), "application/json")
    store.put_bytes(normalized_key, parsed.normalized_text.encode("utf-8"), "text/plain")
    for page in parsed.manifest["pages"]:
        if page["page_no"] in parsed.page_images:
            store.put_bytes(page["key"], parsed.page_images[page["page_no"]], "image/png")
    for table in parsed.manifest["tables"]:
        payload = parsed.table_payloads.get(table["item_ref"])
        if payload is not None:
            store.put_bytes(table["key"], json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json")
    for fig in parsed.manifest["figures"]:
        raw = parsed.figure_images.get(fig["item_ref"])
        if raw is not None:
            store.put_bytes(fig["key"], raw, "image/png")
    store.put_bytes(manifest_key, json.dumps(parsed.manifest, ensure_ascii=False).encode("utf-8"), "application/json")
    return {
        "docling_json_key": docling_key,
        "normalized_text_key": normalized_key,
        "manifest_key": manifest_key,
    }


def load_parse_artifacts(store, manifest: dict[str, Any]) -> ParsedDocument:
    docling_json = json.loads(store.get_bytes(manifest["docling_json_key"]).decode("utf-8"))
    normalized_text = store.get_bytes(manifest["normalized_text_key"]).decode("utf-8")
    table_payloads: dict[str, dict[str, Any]] = {}
    for table in manifest.get("tables", []):
        if "key" in table:
            table_payloads[table["item_ref"]] = json.loads(store.get_bytes(table["key"]).decode("utf-8"))
    figure_payloads: dict[str, dict[str, Any]] = {}
    for fig in manifest.get("figures", []):
        figure_payloads[fig["item_ref"]] = {
            "item_ref": fig["item_ref"],
            "captions": fig.get("captions", []),
            "page_numbers": fig.get("page_numbers", []),
            "has_image": fig.get("has_image", False),
        }
    return ParsedDocument(
        docling_json=docling_json,
        normalized_text=normalized_text,
        manifest=manifest,
        table_payloads=table_payloads,
        figure_payloads=figure_payloads,
    )


def load_page_images(store, manifest: dict[str, Any]) -> dict[int, bytes]:
    images: dict[int, bytes] = {}
    for page in manifest.get("pages", []):
        key = page.get("key")
        if key:
            images[int(page["page_no"])] = store.get_bytes(key)
    return images
