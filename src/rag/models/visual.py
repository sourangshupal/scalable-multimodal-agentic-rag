from __future__ import annotations

import hashlib
import io
from typing import Any

import numpy as np


def _normalized_vectors(seed: bytes, count: int, dim: int) -> list[list[float]]:
    rng = np.random.default_rng(int.from_bytes(seed[:8], "little") % (2**32))
    vectors = rng.standard_normal((count, dim)).astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).tolist()


class FixtureVisualEncoder:
    """Deterministic hash-based page patch embeddings for offline/fixture mode.

    Provides the right shapes and pipeline mechanics for MaxSim retrieval; it does not model
    image semantics. Real retrieval quality requires the ColPali backend.
    """

    def __init__(self, dimension: int, patches_per_page: int, model_fp: str) -> None:
        self.dimension = dimension
        self.patches_per_page = patches_per_page
        self.model_fp = model_fp

    def encode_page_images(self, images: list[bytes]) -> list[list[list[float]]]:
        out: list[list[list[float]]] = []
        for image in images:
            seed = hashlib.sha256(image).digest()
            out.append(_normalized_vectors(seed, self.patches_per_page, self.dimension))
        return out

    def encode_query(self, query: str) -> list[list[float]]:
        seed = hashlib.sha256(query.encode("utf-8")).digest()
        return _normalized_vectors(seed, 4, self.dimension)[0:1] + _normalized_vectors(
            hashlib.sha256(seed + b"q").digest(), 3, self.dimension
        )


class ColPaliVisualEncoder:
    def __init__(self, model_id: str, model_fp: str) -> None:
        self.model_id = model_id
        self.model_fp = model_fp
        self._torch: Any = None
        self.model: Any = None
        self.processor: Any = None
        self.device = "cpu"
        self._dimension: int | None = None

    def _ensure(self) -> None:
        if self.model is not None:
            return
        try:
            import torch
            from colpali_engine.models import ColPali, ColPaliProcessor
        except ImportError as exc:
            raise RuntimeError("ColPali backend requested but colpali-engine/torch are unavailable.") from exc
        self._torch = torch
        if torch.cuda.is_available():
            self.device = "cuda"
            dtype = torch.bfloat16
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            self.device = "mps"
            dtype = torch.float32
        else:
            self.device = "cpu"
            dtype = torch.float32
        self.model = ColPali.from_pretrained(self.model_id, torch_dtype=dtype).to(self.device).eval()
        self.processor = ColPaliProcessor.from_pretrained(self.model_id)

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._ensure()
            from PIL import Image

            image = Image.new("RGB", (32, 32), color="white")
            vectors = self.encode_page_images([self._png_bytes(image)])
            self._dimension = len(vectors[0][0])
        return self._dimension

    @staticmethod
    def _png_bytes(image: Any) -> bytes:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()

    def _to_float_lists(self, output: Any) -> list[list[list[float]]]:
        torch = self._torch
        if torch.is_tensor(output):
            output = output.detach().to("cpu", dtype=torch.float32)
            return output.tolist()
        if isinstance(output, (list, tuple)):
            return [item.detach().to("cpu", dtype=torch.float32).tolist() for item in output]
        raise TypeError(f"Unsupported ColPali output type: {type(output)!r}")

    def encode_page_images(self, images: list[bytes]) -> list[list[list[float]]]:
        from PIL import Image

        self._ensure()
        pil_images = [Image.open(io.BytesIO(raw)).convert("RGB") for raw in images]
        processed = self.processor.process_images(pil_images).to(self.device)
        with self._torch.no_grad():
            embeddings = self.model(**processed)
        result = self._to_float_lists(embeddings)
        if isinstance(result[0][0], float):
            return [[row] for row in result]
        return result

    def encode_query(self, query: str) -> list[list[float]]:
        self._ensure()
        processed = self.processor.process_queries([query]).to(self.device)
        with self._torch.no_grad():
            embeddings = self.model(**processed)
        result = self._to_float_lists(embeddings)
        if isinstance(result[0][0], float):
            return [row for row in result]
        return result[0]
