from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rag.config import Fingerprints, Settings, compute_fingerprints
from rag.domain.ports import DenseEncoder, Reranker, SparseEncoder, VisualEncoder
from rag.models.embeddings import (
    FastEmbedSparseEncoder,
    FixtureDenseEncoder,
    FixtureSparseEncoder,
    FlagEmbeddingDenseEncoder,
    OpenAICompatibleDenseEncoder,
)
from rag.models.llm import FixtureProvider, LLMProvider, OpenAICompatibleProvider
from rag.models.rerank import FixtureReranker, FlagEmbeddingReranker, OpenAICompatibleReranker
from rag.models.visual import ColPaliVisualEncoder, FixtureVisualEncoder


@dataclass
class ModelRegistry:
    settings: Settings
    fingerprints: Fingerprints
    dense: DenseEncoder
    sparse: SparseEncoder
    reranker: Reranker
    visual: VisualEncoder
    llm: LLMProvider
    vlm: LLMProvider


def _build_llm(settings: Settings, model_fp: str, *, role: str) -> LLMProvider:
    if role == "llm":
        backend = settings.llm_backend
        base_url, api_key, model = settings.llm_base_url, settings.llm_api_key, settings.llm_model
    else:
        backend = settings.vlm_backend
        base_url, api_key, model = settings.vlm_base_url, settings.vlm_api_key, settings.vlm_model
    if backend == "fixture":
        return FixtureProvider(model_fp=model_fp)
    if not base_url or not model:
        raise ValueError(f"{role.upper()}_BASE_URL and {role.upper()}_MODEL must be set for openai_compatible backend")
    return OpenAICompatibleProvider(base_url=base_url, api_key=api_key, model=model, model_fp=model_fp)


def build_registry(
    settings: Settings,
    *,
    overrides: dict[str, Any] | None = None,
) -> ModelRegistry:
    fp = compute_fingerprints(settings)
    overrides = overrides or {}
    components: dict[str, Any] = {}

    if settings.embedding_backend == "fixture":
        components["dense"] = FixtureDenseEncoder(settings.embedding_dim, fp.dense)
    elif settings.embedding_backend == "openai_compatible":
        embedding_base_url = settings.embedding_base_url or settings.llm_base_url
        embedding_api_key = settings.embedding_api_key or settings.llm_api_key
        if not embedding_base_url or not settings.dense_model_id:
            raise ValueError(
                "EMBEDDING_BASE_URL (or LLM_BASE_URL) and DENSE_MODEL_ID must be set for the openai_compatible embedding backend"
            )
        components["dense"] = OpenAICompatibleDenseEncoder(
            base_url=embedding_base_url,
            api_key=embedding_api_key,
            model_id=settings.dense_model_id,
            model_fp=fp.dense,
            dimensions=settings.embedding_dimensions,
            query_instruction=settings.embedding_query_instruction,
        )
    else:
        components["dense"] = FlagEmbeddingDenseEncoder(settings.dense_model_id, fp.dense)

    if settings.sparse_backend == "fixture":
        components["sparse"] = FixtureSparseEncoder(fp.sparse)
    else:
        components["sparse"] = FastEmbedSparseEncoder(settings.sparse_model_id, fp.sparse)

    if settings.rerank_backend == "fixture":
        components["reranker"] = FixtureReranker(fp.rerank)
    elif settings.rerank_backend == "openai_compatible":
        rerank_base_url = settings.rerank_base_url or settings.llm_base_url
        rerank_api_key = settings.rerank_api_key or settings.llm_api_key
        if not rerank_base_url or not settings.reranker_model_id:
            raise ValueError(
                "RERANK_BASE_URL (or LLM_BASE_URL) and RERANKER_MODEL_ID must be set for the openai_compatible rerank backend"
            )
        components["reranker"] = OpenAICompatibleReranker(
            base_url=rerank_base_url,
            api_key=rerank_api_key,
            model_id=settings.reranker_model_id,
            model_fp=fp.rerank,
        )
    else:
        components["reranker"] = FlagEmbeddingReranker(settings.reranker_model_id, fp.rerank)

    if settings.visual_backend == "fixture":
        components["visual"] = FixtureVisualEncoder(settings.visual_dim, settings.visual_patches_per_page, fp.visual)
    else:
        if not settings.visual_model_id:
            raise ValueError("VISUAL_MODEL_ID must be set for the colpali visual backend")
        components["visual"] = ColPaliVisualEncoder(settings.visual_model_id, fp.visual)

    components["llm"] = _build_llm(settings, fp.llm, role="llm")
    components["vlm"] = _build_llm(settings, fp.vlm, role="vlm")

    components.update(overrides)
    return ModelRegistry(
        settings=settings,
        fingerprints=fp,
        dense=components["dense"],
        sparse=components["sparse"],
        reranker=components["reranker"],
        visual=components["visual"],
        llm=components["llm"],
        vlm=components["vlm"],
    )
