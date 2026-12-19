import typing

from digikala_assistant.analytics.categories import KINDS
from digikala_assistant.analytics.extract import (
    EXAMPLES,
    AnalyticsRequest,
    extract_messages,
    make_extractor,
)
from digikala_assistant.llm.fake import FakeClient
from digikala_assistant.llm.types import LLMError, LLMResponse, Usage


def _reply(text: str) -> LLMResponse:
    return LLMResponse(text=text, model="fake", usage=Usage(), latency_s=0.1)


def _rank(query, k):
    return ["الف", "ب"][:k]


def test_schema_kinds_match_the_tool_kinds():
    allowed = typing.get_args(AnalyticsRequest.model_fields["kind"].annotation)
    assert set(allowed) == {*KINDS, "none"}


def test_valid_reply_is_parsed():
    client = FakeClient([_reply('{"kind": "top_brands", "category": "الف"}')])
    result = make_extractor(client, _rank)("q")
    assert result == AnalyticsRequest(kind="top_brands", category="الف")


def test_bad_replies_and_failed_calls_give_none():
    client = FakeClient(
        [_reply('{"kind": "average", "category": "x"}'), _reply("nope"), LLMError("down")]
    )
    extract = make_extractor(client, _rank)
    assert [extract("q") for _ in range(3)] == [None, None, None]


def test_prompt_lists_candidates_for_the_query_and_examples_cover_every_kind():
    messages = extract_messages("سوال من", ["الف", "ب"])
    assert messages[-1].role == "user"
    assert "- الف" in messages[-1].content and "سوال من" in messages[-1].content
    assert {kind for _, _, (kind, _) in EXAMPLES} == {*KINDS, "none"}
