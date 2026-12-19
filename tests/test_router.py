from digikala_assistant.graph.router import classify_intent, make_classifier, router_messages
from digikala_assistant.llm.fake import FakeClient
from digikala_assistant.llm.types import LLMError, LLMResponse, Usage


def _reply(text: str) -> LLMResponse:
    return LLMResponse(text=text, model="fake", usage=Usage(), latency_s=0.1)


def test_valid_reply_is_parsed():
    client = FakeClient([_reply('{"intent": "compare"}')])
    assert classify_intent(client, "q") == "compare"


def test_unknown_label_and_malformed_replies_give_none():
    client = FakeClient([_reply('{"intent": "buy"}'), _reply("not json"), _reply('{"other": 1}')])
    assert [classify_intent(client, "q") for _ in range(3)] == [None, None, None]


def test_failed_call_gives_none_and_the_agent_wrapper_falls_back_to_unsupported():
    client = FakeClient([LLMError("down"), LLMError("down")])
    assert classify_intent(client, "q") is None
    assert make_classifier(client)("q") == "unsupported"


def test_messages_end_with_the_query_after_balanced_examples():
    messages = router_messages("سلام")
    assert messages[0].role == "system" and messages[-1].content == "سلام"
    assert len(messages) % 2 == 0


def test_analytics_is_a_valid_intent():
    client = FakeClient([_reply('{"intent": "analytics"}')])
    assert classify_intent(client, "q") == "analytics"
