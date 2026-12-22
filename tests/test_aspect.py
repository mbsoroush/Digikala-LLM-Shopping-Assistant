import pytest

from digikala_assistant.generation.aspect import AspectQuestion, make_aspect_rewriter
from digikala_assistant.generation.compare import compare_by_aspect
from digikala_assistant.llm.fake import FakeClient
from digikala_assistant.llm.types import LLMError, LLMResponse, RateLimitError, Usage
from digikala_assistant.retrieval.hybrid import Retrieved
from digikala_assistant.retrieval.reviews import Chunk

ANSWER = '{"abstain": false, "claims": [{"text": "x", "review_ids": [1]}]}'


def _reply(text: str) -> LLMResponse:
    return LLMResponse(text, "fake", Usage(), 0.1)


class StubRetriever:
    def retrieve(self, product_id, query, k, depth):
        chunk = Chunk(product_id * 100, product_id, product_id, 0, "نظر", None, None, 0)
        return Retrieved((chunk,), (product_id,), 1.0)


def test_rewriter_parses_the_reply_and_strips_whitespace():
    client = FakeClient([_reply('{"aspect": " کیفیت ", "question": "کیفیتش چطوره؟"}')])
    assert make_aspect_rewriter(client)("q") == AspectQuestion("کیفیت", "کیفیتش چطوره؟")


def test_rewriter_returns_none_for_bad_replies_and_failed_calls():
    client = FakeClient([_reply("nope"), _reply('{"aspect": 1}'), LLMError("down")])
    rewrite = make_aspect_rewriter(client)
    assert [rewrite("q") for _ in range(3)] == [None, None, None]


def test_rewriter_lets_rate_limit_errors_stop_the_run():
    with pytest.raises(RateLimitError):
        make_aspect_rewriter(FakeClient([RateLimitError("slow", 5.0)]))("q")


def test_each_product_is_asked_the_rewritten_question():
    client = FakeClient([_reply(ANSWER), _reply(ANSWER)])

    def rewrite(query):
        return AspectQuestion("کیفیت", "کیفیتش چطوره؟")

    result = compare_by_aspect(rewrite, client, StubRetriever(), "prompt", "کدومشون بهتره؟", (1, 2))
    assert result.aspect == "کیفیت" and result.question == "کدومشون بهتره؟"
    assert len(client.calls) == 2
    for call in client.calls:
        assert "کیفیتش چطوره؟" in call[0][1].content


def test_no_aspect_means_no_model_call_and_no_comparison():
    client = FakeClient([])

    def rewrite(query):
        return AspectQuestion("", "")

    assert compare_by_aspect(rewrite, client, StubRetriever(), "prompt", "q", (1, 2)) is None
    assert client.calls == []


def test_a_failed_rewrite_falls_back_to_the_original_question():
    client = FakeClient([_reply(ANSWER), _reply(ANSWER)])

    def rewrite(query):
        return None

    result = compare_by_aspect(rewrite, client, StubRetriever(), "prompt", "سوال اصلی", (1, 2))
    assert result.aspect is None
    assert "سوال اصلی" in client.calls[0][0][1].content
