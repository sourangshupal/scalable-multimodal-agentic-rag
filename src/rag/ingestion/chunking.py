from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rag.config import Settings, canonical_json
from rag.domain.errors import PermanentIngestionError
from rag.domain.ids import sha256_text
from rag.ingestion.diff import compare_multisets  # noqa: F401 (re-export convenience)
from rag.ingestion.normalize import normalize_for_content_hash

TABLE_LABELS = {"table"}
FIGURE_LABELS = {"picture"}
HEADING_LABELS = {"section_header", "title"}


@dataclass
class ChunkDraft:
    ordinal: int
    modality: str
    section_path: list[str]
    page_start: int | None
    page_end: int | None
    text: str
    embedding_input: str
    content_hash: str
    embedding_input_hash: str
    provenance: dict[str, Any] = field(default_factory=dict)
    parent_ref: str = ""
    artifact_key: str | None = None
    id: Any = None


def _prov_pages(item: Any) -> list[int]:
    pages = set()
    for prov in getattr(item, "prov", []) or []:
        page_no = getattr(prov, "page_no", None)
        if page_no is not None:
            pages.add(int(page_no))
    return sorted(pages)


def _prov_bboxes(item: Any) -> list[dict[str, Any]]:
    boxes = []
    for prov in getattr(item, "prov", []) or []:
        bbox = getattr(prov, "bbox", None)
        if bbox is None:
            continue
        origin = getattr(bbox, "coord_origin", None)
        boxes.append(
            {
                "page": int(prov.page_no),
                "left": float(bbox.l),
                "top": float(bbox.t),
                "right": float(bbox.r),
                "bottom": float(bbox.b),
                "origin": origin.value if origin is not None and hasattr(origin, "value") else str(origin),
                "units": "pdf_points",
            }
        )
    return boxes


def _chunk_from_hybrid(
    chunker: Any,
    chunk: Any,
    ordinal: int,
    table_keys: dict[str, str],
    figure_keys: dict[str, str],
    chunker_fp: str,
) -> ChunkDraft:
    items = list(chunk.meta.doc_items or [])
    labels = {str(di.label).lower() for di in items}
    modality = "text"
    if labels & TABLE_LABELS:
        modality = "table"
    elif labels & FIGURE_LABELS:
        modality = "figure"
    headings = list(chunk.meta.headings or [])
    pages: list[int] = []
    boxes: list[dict[str, Any]] = []
    refs: list[str] = []
    artifact_key: str | None = None
    for di in items:
        refs.append(str(di.self_ref))
        pages.extend(_prov_pages(di))
        boxes.extend(_prov_bboxes(di))
        if str(di.self_ref) in table_keys:
            artifact_key = table_keys[str(di.self_ref)]
        if artifact_key is None and str(di.self_ref) in figure_keys:
            artifact_key = figure_keys[str(di.self_ref)]
    pages = sorted(set(pages))
    text = chunk.text
    embedding_input = chunker.contextualize(chunk)
    return ChunkDraft(
        ordinal=ordinal,
        modality=modality,
        section_path=headings,
        page_start=pages[0] if pages else None,
        page_end=pages[-1] if pages else None,
        text=text,
        embedding_input=embedding_input,
        content_hash=sha256_text(normalize_for_content_hash(text)),
        embedding_input_hash=sha256_text(embedding_input),
        provenance={
            "source_item_refs": refs,
            "bboxes": boxes,
            "labels": sorted(labels),
        },
        parent_ref=canonical_json(headings),
        artifact_key=artifact_key,
    )


def _chunk_hybrid(
    docling_json: dict[str, Any],
    table_keys: dict[str, str],
    figure_keys: dict[str, str],
    settings: Settings,
    chunker_fp: str,
) -> list[ChunkDraft]:
    try:
        from docling.chunking import HybridChunker  # noqa: F401
        from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
        from docling_core.types.doc import DoclingDocument
    except ImportError as exc:
        raise PermanentIngestionError(
            "Docling chunker unavailable; set CHUNKER_BACKEND=deterministic for offline mode",
            code="CHUNKER_UNAVAILABLE",
        ) from exc
    try:
        tokenizer = HuggingFaceTokenizer.from_pretrained(model_name=settings.dense_model_id, max_tokens=settings.chunk_max_tokens)
        chunker = HybridChunker(tokenizer=tokenizer, merge_peers=True)
        document = DoclingDocument.model_validate(docling_json)
        chunks = list(chunker.chunk(dl_doc=document))
    except Exception as exc:
        raise PermanentIngestionError(
            f"Chunker failed ({type(exc).__name__}). Run 'make models' to prewarm or set CHUNKER_BACKEND=deterministic.",
            code="CHUNKER_FAILED",
        ) from exc
    drafts: list[ChunkDraft] = []
    for ordinal, chunk in enumerate(chunks):
        drafts.append(_chunk_from_hybrid(chunker, chunk, ordinal, table_keys, figure_keys, chunker_fp))
    return drafts


def _chunk_deterministic(
    docling_json: dict[str, Any],
    tables_by_ref: dict[str, dict[str, Any]],
    figures_by_ref: dict[str, dict[str, Any]],
    settings: Settings,
    chunker_fp: str,
) -> list[ChunkDraft]:
    """Structure-aware fallback chunker that walks Docling items without downloading a tokenizer."""
    from docling_core.types.doc import DoclingDocument

    document = DoclingDocument.model_validate(docling_json)
    budget = max(50, settings.chunk_max_tokens)
    drafts: list[ChunkDraft] = []
    section_path: list[str] = []
    buffer_texts: list[str] = []
    buffer_refs: list[str] = []
    buffer_pages: list[int] = []
    buffer_boxes: list[dict[str, Any]] = []
    buffer_labels: set[str] = set()
    buffer_modality = "text"
    buffer_artifact: str | None = None
    tokens = 0

    def flush() -> None:
        nonlocal buffer_texts, buffer_refs, buffer_pages, buffer_boxes, buffer_labels, buffer_modality, buffer_artifact, tokens
        if not buffer_texts:
            return
        text = "\n\n".join(buffer_texts)
        embedding_input = (" > ".join(section_path) + "\n" + text) if section_path else text
        pages = sorted(set(buffer_pages))
        ordinal = len(drafts)
        drafts.append(
            ChunkDraft(
                ordinal=ordinal,
                modality=buffer_modality,
                section_path=list(section_path),
                page_start=pages[0] if pages else None,
                page_end=pages[-1] if pages else None,
                text=text,
                embedding_input=embedding_input,
                content_hash=sha256_text(normalize_for_content_hash(text)),
                embedding_input_hash=sha256_text(embedding_input),
                provenance={
                    "source_item_refs": list(buffer_refs),
                    "bboxes": list(buffer_boxes),
                    "labels": sorted(buffer_labels),
                },
                parent_ref=canonical_json(section_path),
                artifact_key=buffer_artifact,
            )
        )
        buffer_texts = []
        buffer_refs = []
        buffer_pages = []
        buffer_boxes = []
        buffer_labels = set()
        buffer_modality = "text"
        buffer_artifact = None
        tokens = 0

    for item, level in document.iterate_items():
        label = str(getattr(item, "label", "text")).lower()
        self_ref = str(getattr(item, "self_ref", ""))
        if label in HEADING_LABELS:
            flush()
            heading_text = getattr(item, "text", "") or ""
            depth = max(0, int(level or 0))
            section_path = section_path[:depth] + [heading_text] if heading_text else section_path
            continue
        if label in TABLE_LABELS:
            flush()
            payload = tables_by_ref.get(self_ref, {})
            grid = payload.get("grid") or []
            table_text = "\n".join(" | ".join(str(cell) for cell in row) for row in grid)
            captions = payload.get("captions") or []
            combined = "\n".join([*captions, table_text]).strip()
            if combined:
                embedding_input = (" > ".join(section_path) + "\n" + combined) if section_path else combined
                ordinal = len(drafts)
                pages = payload.get("page_numbers") or _prov_pages(item)
                drafts.append(
                    ChunkDraft(
                        ordinal=ordinal,
                        modality="table",
                        section_path=list(section_path),
                        page_start=min(pages) if pages else None,
                        page_end=max(pages) if pages else None,
                        text=combined,
                        embedding_input=embedding_input,
                        content_hash=sha256_text(normalize_for_content_hash(combined)),
                        embedding_input_hash=sha256_text(embedding_input),
                        provenance={
                            "source_item_refs": [self_ref],
                            "bboxes": _prov_bboxes(item),
                            "labels": [label],
                        },
                        parent_ref=canonical_json(section_path),
                        artifact_key=payload.get("key"),
                    )
                )
            continue
        if label in FIGURE_LABELS:
            flush()
            payload = figures_by_ref.get(self_ref, {})
            captions = payload.get("captions") or []
            text = "\n".join(captions).strip() or "[Figure]"
            embedding_input = (" > ".join(section_path) + "\n" + text) if section_path else text
            ordinal = len(drafts)
            pages = payload.get("page_numbers") or _prov_pages(item)
            drafts.append(
                ChunkDraft(
                    ordinal=ordinal,
                    modality="figure",
                    section_path=list(section_path),
                    page_start=min(pages) if pages else None,
                    page_end=max(pages) if pages else None,
                    text=text,
                    embedding_input=embedding_input,
                    content_hash=sha256_text(normalize_for_content_hash(text)),
                    embedding_input_hash=sha256_text(embedding_input),
                    provenance={
                        "source_item_refs": [self_ref],
                        "bboxes": _prov_bboxes(item),
                        "labels": [label],
                    },
                    parent_ref=canonical_json(section_path),
                    artifact_key=payload.get("key"),
                )
            )
            continue
        item_text = getattr(item, "text", None)
        if not item_text:
            continue
        item_tokens = len(item_text.split())
        if tokens + item_tokens > budget and buffer_texts:
            flush()
        buffer_texts.append(item_text)
        buffer_refs.append(self_ref)
        buffer_pages.extend(_prov_pages(item))
        buffer_boxes.extend(_prov_bboxes(item))
        buffer_labels.add(label)
        tokens += item_tokens
    flush()
    return drafts


def build_chunks(
    docling_json: dict[str, Any],
    parsed_manifest: dict[str, Any],
    table_payloads: dict[str, dict[str, Any]],
    figure_payloads: dict[str, dict[str, Any]],
    settings: Settings,
    chunker_fp: str,
) -> list[ChunkDraft]:
    table_keys = {table["item_ref"]: table.get("key") for table in parsed_manifest.get("tables", []) if table.get("key")}
    figure_keys = {fig["item_ref"]: fig.get("key") for fig in parsed_manifest.get("figures", []) if fig.get("key")}
    if settings.chunker_backend == "hybrid":
        drafts = _chunk_hybrid(docling_json, table_keys, figure_keys, settings, chunker_fp)
    else:
        drafts = _chunk_deterministic(docling_json, table_payloads, figure_payloads, settings, chunker_fp)
    return drafts
