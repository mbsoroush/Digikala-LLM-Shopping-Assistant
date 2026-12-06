import pytest

from digikala_assistant.evaluation.extraction import CategoryIndex, ExtractedFilters
from digikala_assistant.evaluation.extraction_llm import (
    ExactFirstIndex,
    candidate_recall,
    choose_messages,
    free_messages,
    make_predictor,
    parse_filters,
    select_hard,
)
from digikala_assistant.llm.fake import FakeClient
from digikala_assistant.llm.types import LLMResponse, Message, PermanentError, Usage

NAMES = ["کیف دوشی", "کیف پول", "پوشک کودک و نوزاد", "لاک ناخن"]
VALID = '{"category": "لاک ناخن", "cheap": true, "satisfaction": "high"}'


def _reply(text):
    return LLMResponse(text, "fake", Usage(5, 5), 0.01)


def test_parse_filters():
    assert parse_filters(VALID) == ExtractedFilters(
        category="لاک ناخن", cheap=True, satisfaction="high"
    )
    assert parse_filters("not json") is None
    assert parse_filters('{"category": "x"}') is None
    assert parse_filters('{"category": "x", "cheap": true, "satisfaction": "medium"}') is None
    assert parse_filters(VALID[:-1] + ', "extra": 1}') is None


def test_free_messages_structure():
    messages = free_messages("سلام")

    assert messages[0].role == "system"
    assert messages[-1] == Message("user", "سلام")
    roles = [message.role for message in messages[1:]]
    assert roles == ["user", "assistant"] * ((len(messages) - 2) // 2) + ["user"]
    assistants = [message for message in messages if message.role == "assistant"]
    assert all(parse_filters(message.content) is not None for message in assistants)


def test_choose_messages_list_candidates():
    messages = choose_messages("کیف می‌خوام", ["کیف دوشی", "کیف پول"])

    last = messages[-1].content
    assert "- کیف دوشی" in last and "- کیف پول" in last and "کیف می‌خوام" in last
    assistants = [message for message in messages if message.role == "assistant"]
    assert all(parse_filters(message.content) is not None for message in assistants)


def test_predictor_free_handles_valid_invalid_and_failed_calls():
    client = FakeClient([_reply(VALID), _reply("garbage"), PermanentError("down")])
    predict = make_predictor(client, "free", CategoryIndex(NAMES), 3)

    assert predict("q1") == ExtractedFilters(category="لاک ناخن", cheap=True, satisfaction="high")
    assert predict("q2") is None
    assert predict("q3") is None
    assert client.calls[0][1] == {"temperature": 0.0, "max_tokens": 120}


def test_predictor_choose_sends_candidates():
    client = FakeClient([_reply(VALID)])
    predict = make_predictor(client, "choose", CategoryIndex(NAMES), 2)

    predict("لاک ناخن می‌خوام")

    assert "- لاک ناخن" in client.calls[0][0][-1].content


def test_predictor_rejects_unknown_mode():
    with pytest.raises(ValueError):
        make_predictor(FakeClient([]), "other", CategoryIndex(NAMES))


def test_exact_first_index():
    base = CategoryIndex(NAMES)
    index = ExactFirstIndex(NAMES, base)

    assert index.rank("کیف پول", 3) == ["کیف پول"]
    assert index.rank("پوشک بچه", 3)[0] == "پوشک کودک و نوزاد"
    assert index.rank("", 3) == []


def test_candidate_recall():
    index = CategoryIndex(NAMES)
    items = [
        {"query": "لاک ناخن", "category": "لاک ناخن"},
        {"query": "لاک ناخن", "category": "کیف پول"},
        {"query": "x", "category": None},
    ]
    assert candidate_recall(items, index, 2) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        candidate_recall([{"query": "x", "category": None}], index, 2)


def test_select_hard_partitions_by_split():
    items = [{"id": f"hard-{i:03d}"} for i in range(60)]
    dev = select_hard(items, "dev")
    test = select_hard(items, "test")

    assert len(dev) + len(test) == 60
    assert {item["id"] for item in dev}.isdisjoint({item["id"] for item in test})
    assert len(select_hard(items, "all")) == 60
    with pytest.raises(ValueError):
        select_hard(items, "train")
