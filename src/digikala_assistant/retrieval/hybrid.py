"""Hybrid review retrieval: BM25 and dense rankings fused per product."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from digikala_assistant.retrieval.dense import Embedder
from digikala_assistant.retrieval.reviews import Chunk, ReviewIndex


def rrf(rankings: Sequence[Sequence[int]], k: int = 60) -> list[int]:
    """Reciprocal rank fusion; ties are broken by item id."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for position, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (k + position)
    return [item for item, _ in sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))]


def dense_ranking(
    matrix: np.ndarray, chunks: Sequence[Chunk], vector: np.ndarray, top_k: int
) -> tuple[list[int], float]:
    """Comment ids ranked by their best chunk's cosine similarity, plus the top similarity."""
    if len(chunks) == 0:
        return [], float("-inf")
    similarity = matrix @ vector
    order = np.argsort(-similarity, kind="stable")
    ranked: list[int] = []
    for index in order:
        comment_id = chunks[index].comment_id
        if comment_id not in ranked:
            ranked.append(comment_id)
        if len(ranked) == top_k:
            break
    return ranked, float(similarity[order[0]])


def ranked_comments(
    index: ReviewIndex, product_id: int, query: str, min_coverage: float, top_k: int
) -> list[int]:
    hits = index.search_product(product_id, query, top_k * 3, min_coverage)
    seen: list[int] = []
    for chunk, _ in hits:
        if chunk.comment_id not in seen:
            seen.append(chunk.comment_id)
    return seen[:top_k]


@dataclass(frozen=True)
class Retrieved:
    chunks: tuple[Chunk, ...]
    comment_ids: tuple[int, ...]
    top_similarity: float


class HybridReviewRetriever:
    """Reviews of one product ranked by fusing BM25 with dense similarity."""

    def __init__(self, index: ReviewIndex, embedder: Embedder) -> None:
        self.index = index
        self.embedder = embedder
        self._matrices: dict[int, np.ndarray] = {}

    def _chunks(self, product_id: int) -> list[Chunk]:
        ids = sorted(self.index.by_product.get(product_id, ()))
        return [self.index.chunks[chunk_id] for chunk_id in ids]

    def _matrix(self, product_id: int, chunks: Sequence[Chunk]) -> np.ndarray:
        if product_id not in self._matrices:
            self._matrices[product_id] = self.embedder.embed_passages([c.text for c in chunks])
        return self._matrices[product_id]

    def retrieve(self, product_id: int, query: str, k: int = 5, depth: int = 30) -> Retrieved:
        chunks = self._chunks(product_id)
        if not chunks:
            return Retrieved((), (), float("-inf"))
        bm25 = ranked_comments(self.index, product_id, query, 0.0, depth)
        vector = self.embedder.embed_queries([query])[0]
        dense, top = dense_ranking(self._matrix(product_id, chunks), chunks, vector, depth)
        fused = rrf([bm25, dense])
        first = {chunk.comment_id: chunk for chunk in chunks if chunk.part == 0}
        picked = tuple(first[cid] for cid in fused[:k] if cid in first)
        return Retrieved(picked, tuple(chunk.comment_id for chunk in picked), top)
