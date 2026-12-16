import numpy as np

from digikala_assistant.generation.qa import answer_review_question
from digikala_assistant.llm.fake import FakeClient
from digikala_assistant.llm.types import LLMResponse, Usage
from digikala_assistant.retrieval.hybrid import HybridReviewRetriever
from digikala_assistant.retrieval.reviews import ReviewIndex, chunks_from_rows

ANSWER = '{"abstain": false, "claims": [{"text": "x", "review_ids": [1]}]}'


class FakeEmbedder:
    def _embed(self, texts):
        matrix = np.array([[float("نشت" in t), float("بو" in t), 0.1] for t in texts])
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

    def embed_passages(self, texts):
        return self._embed(texts)

    def embed_queries(self, texts):
        return self._embed(texts)


def _retriever() -> HybridReviewRetriever:
    rows = [
        (1, 10, None, "نشت نشت", None, None, 4.0, None, 0),
        (2, 10, None, "بو", None, None, 4.0, None, 0),
        (4, 20, None, "ماده سمی", None, None, 4.0, None, 0),
    ]
    index = ReviewIndex().fit_chunks(chunks_from_rows(rows))
    return HybridReviewRetriever(index, FakeEmbedder())


def test_answer_uses_only_the_products_reviews():
    client = FakeClient([LLMResponse(ANSWER, "fake", Usage(), 0.1)])
    generation = answer_review_question(client, _retriever(), "prompt", "نشت", 10)
    user = client.calls[0][0][1].content
    assert "نشت نشت" in user and "ماده سمی" not in user
    assert generation.verdict.ok and generation.context_ids[0] == 1


def test_product_without_reviews_abstains_without_a_model_call():
    client = FakeClient([])
    generation = answer_review_question(client, _retriever(), "prompt", "نشت", 99)
    assert client.calls == []
    assert generation.answer is not None and generation.answer.abstain
