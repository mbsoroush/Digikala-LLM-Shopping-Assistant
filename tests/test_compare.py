import numpy as np
import pytest

from digikala_assistant.generation.compare import compare_products, render_comparison
from digikala_assistant.llm.fake import FakeClient
from digikala_assistant.llm.types import LLMResponse, Usage
from digikala_assistant.retrieval.hybrid import HybridReviewRetriever
from digikala_assistant.retrieval.reviews import ReviewIndex, chunks_from_rows

ANSWER = '{"abstain": false, "claims": [{"text": "x", "review_ids": [1]}]}'
ABSTAIN = '{"abstain": true, "claims": []}'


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


def _reply(text: str) -> LLMResponse:
    return LLMResponse(text=text, model="fake", usage=Usage(), latency_s=0.1)


def test_each_side_sees_only_its_own_reviews():
    client = FakeClient([_reply(ANSWER), _reply(ANSWER)])
    result = compare_products(client, _retriever(), "prompt", "نشت", (10, 20))
    first_user = client.calls[0][0][1].content
    second_user = client.calls[1][0][1].content
    assert "ماده سمی" not in first_user and "نشت نشت" in first_user
    assert "ماده سمی" in second_user and "نشت نشت" not in second_user
    assert result.status == "both_answered"
    assert result.missing_information == []


def test_one_side_abstains_and_is_reported_as_missing():
    client = FakeClient([_reply(ANSWER), _reply(ABSTAIN)])
    result = compare_products(client, _retriever(), "prompt", "نشت", (10, 20))
    assert result.status == "one_abstained"
    assert result.missing_information == [20]
    text = render_comparison(result, ("A", "B"))
    assert "A:" in text and "B:" in text and "اطلاعات کافی" in text


def test_invalid_citation_makes_the_comparison_incomplete():
    bad = '{"abstain": false, "claims": [{"text": "x", "review_ids": [9]}]}'
    client = FakeClient([_reply(bad), _reply(ANSWER)])
    result = compare_products(client, _retriever(), "prompt", "نشت", (10, 20))
    assert result.status == "incomplete"
    assert "(no valid answer)" in render_comparison(result, ("A", "B"))


def test_product_without_reviews_abstains_without_calling_the_model():
    client = FakeClient([_reply(ANSWER)])
    result = compare_products(client, _retriever(), "prompt", "نشت", (10, 99))
    assert len(client.calls) == 1
    assert result.status == "one_abstained"
    assert result.missing_information == [99]


def test_same_product_twice_is_rejected():
    with pytest.raises(ValueError):
        compare_products(FakeClient([]), _retriever(), "prompt", "نشت", (10, 10))
