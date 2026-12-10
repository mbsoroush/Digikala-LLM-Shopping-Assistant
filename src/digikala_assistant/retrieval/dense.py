"""Dense embedding models behind a small interface (sentence-transformers backend)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class ModelSpec:
    hf_id: str
    query_prefix: str = ""
    passage_prefix: str = ""
    trust_remote_code: bool = False


MODELS = {
    "bge-m3": ModelSpec("BAAI/bge-m3"),
    "e5-large": ModelSpec("intfloat/multilingual-e5-large", "query: ", "passage: "),
    "e5-base": ModelSpec("intfloat/multilingual-e5-base", "query: ", "passage: "),
    "tooka-sbert": ModelSpec("PartAI/Tooka-SBERT"),
}


class Embedder(Protocol):
    def embed_passages(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray: ...


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


class SentenceTransformerEmbedder:
    def __init__(self, spec: ModelSpec, batch_size: int = 16, device: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        self.spec = spec
        self.batch_size = batch_size
        self.model = SentenceTransformer(
            spec.hf_id, device=device, trust_remote_code=spec.trust_remote_code
        )

    def _encode(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        vectors = self.model.encode(
            [prefix + text for text in texts],
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return normalize_rows(np.asarray(vectors, dtype=np.float32))

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, self.spec.passage_prefix)

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, self.spec.query_prefix)


def build_embedder(name: str, **kwargs) -> Embedder:
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    return SentenceTransformerEmbedder(MODELS[name], **kwargs)
