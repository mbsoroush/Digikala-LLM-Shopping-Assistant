import numpy as np

from digikala_assistant.retrieval.hybrid import HybridReviewRetriever
from digikala_assistant.retrieval.reviews import ReviewIndex, chunks_from_rows


class FakeEmbedder:
    def _embed(self, texts):
        rows = [[float("نشت" in t), float("بو" in t), 0.1] for t in texts]
        matrix = np.array(rows)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

    def embed_passages(self, texts):
        return self._embed(texts)

    def embed_queries(self, texts):
        return self._embed(texts)


def _retriever() -> HybridReviewRetriever:
    rows = [
        (1, 10, None, "نشت نشت", None, None, 4.0, None, 0),
        (2, 10, None, "بو", None, None, 4.0, None, 0),
        (3, 10, None, "نشت بو", None, None, 4.0, None, 0),
        (4, 20, None, "نشت", None, None, 4.0, None, 0),
    ]
    index = ReviewIndex().fit_chunks(chunks_from_rows(rows))
    return HybridReviewRetriever(index, FakeEmbedder())


def test_retrieves_best_review_of_the_requested_product_only():
    result = _retriever().retrieve(10, "نشت", k=2)
    assert result.comment_ids[0] == 1
    assert len(result.comment_ids) == 2
    assert 4 not in result.comment_ids
    assert abs(result.top_similarity - 1.0) < 1e-6


def test_unknown_product_returns_nothing():
    result = _retriever().retrieve(99, "نشت")
    assert result.comment_ids == ()
    assert result.top_similarity == float("-inf")
