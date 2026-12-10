import math

import numpy as np
import pytest

from digikala_assistant.evaluation.dense_retrieval import (
    auc_score,
    dense_ranking,
    dense_runs,
    rrf,
)
from digikala_assistant.evaluation.schema import GoldenItem, Provenance, Task
from digikala_assistant.retrieval.dense import build_embedder, normalize_rows
from digikala_assistant.retrieval.reviews import Chunk

VOCAB = ["نشت", "بو", "رنگ", "کیفیت"]


class FakeEmbedder:
    """Counts vocabulary words: deterministic and torch-free."""

    def _encode(self, texts):
        matrix = np.zeros((len(texts), len(VOCAB)), dtype=np.float32)
        for row, text in enumerate(texts):
            for column, word in enumerate(VOCAB):
                matrix[row, column] = text.count(word)
        return normalize_rows(matrix + 1e-6)

    def embed_passages(self, texts):
        return self._encode(texts)

    def embed_queries(self, texts):
        return self._encode(texts)


def _chunk(chunk_id, comment_id, text, product_id=1):
    return Chunk(chunk_id, comment_id, product_id, 0, text, None, None, 0)


CHUNKS = [_chunk(100, 1, "نشت نشت"), _chunk(200, 2, "بو"), _chunk(300, 3, "نشت بو")]


def test_normalize_rows_gives_unit_norms_and_survives_zero_rows():
    matrix = normalize_rows(np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32))
    assert np.linalg.norm(matrix[0]) == pytest.approx(1.0)
    assert np.all(np.isfinite(matrix))


def test_dense_ranking_orders_by_similarity_and_merges_chunks_of_one_review():
    embedder = FakeEmbedder()
    matrix = embedder.embed_passages([chunk.text for chunk in CHUNKS])
    query = embedder.embed_queries(["نشت"])[0]

    ranked, top = dense_ranking(matrix, CHUNKS, query, 10)

    assert ranked == [1, 3, 2]
    assert top == pytest.approx(1.0, abs=1e-3)

    repeated = [*CHUNKS, _chunk(101, 1, "نشت")]
    matrix = embedder.embed_passages([chunk.text for chunk in repeated])
    ranked, _ = dense_ranking(matrix, repeated, query, 10)
    assert ranked == [1, 3, 2]
    assert dense_ranking(matrix, repeated, query, 2)[0] == [1, 3]


def test_dense_ranking_without_chunks_is_empty():
    ranked, top = dense_ranking(np.zeros((0, 4), dtype=np.float32), [], np.zeros(4), 5)
    assert ranked == []
    assert top == -math.inf


def test_rrf_fuses_rankings_and_breaks_ties_by_id():
    assert rrf([[1, 2, 3], [3, 2, 1]]) == [1, 3, 2]
    assert rrf([[1, 2], [2, 3]]) == [2, 1, 3]
    assert rrf([[], []]) == []


def test_auc_score():
    assert auc_score([3, 4], [1, 2]) == 1.0
    assert auc_score([1], [1]) == 0.5
    assert auc_score([1], [2]) == 0.0
    assert math.isnan(auc_score([], [1]))


def test_dense_runs_returns_rankings_and_top_scores_per_item():
    items = [
        GoldenItem(
            id="a",
            task=Task.REVIEW_QA,
            query="نشت",
            product_ids=[1],
            provenance=Provenance(source="llm_annotated"),
        ),
        GoldenItem(
            id="b",
            task=Task.REVIEW_QA,
            query="نشت",
            product_ids=[9],
            provenance=Provenance(source="llm_annotated"),
        ),
    ]

    run, top = dense_runs(FakeEmbedder(), items, {1: CHUNKS}, 10)

    assert run["a"] == [1, 3, 2]
    assert top["a"] == pytest.approx(1.0, abs=1e-3)
    assert run["b"] == []
    assert top["b"] == -math.inf


def test_build_embedder_rejects_unknown_names_before_loading_anything():
    with pytest.raises(ValueError):
        build_embedder("not-a-model")
