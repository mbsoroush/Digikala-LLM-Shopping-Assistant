import json

from digikala_assistant.generation.grounded import (
    RESPONSE_SCHEMA,
    GroundedAnswer,
    build_messages,
    cited_comment_ids,
    generate,
    load_prompt,
    render_answer,
    verify,
)
from digikala_assistant.llm.fake import FakeClient
from digikala_assistant.llm.types import LLMResponse, PermanentError, Usage

CONTEXT = [(1001, "متن اول"), (1002, "متن دوم"), (1003, "متن سوم")]


def _output(abstain=False, claims=()):
    payload = {
        "abstain": abstain,
        "claims": [{"text": text, "review_ids": ids} for text, ids in claims],
    }
    return json.dumps(payload, ensure_ascii=False)


def _reply(text):
    return LLMResponse(text, "fake", Usage(120, 30), 0.4)


def test_verify_accepts_cited_claims():
    answer, verdict = verify(_output(claims=[("ادعا", [1, 3]), ("ادعای دیگر", [3])]), 3)

    assert answer is not None and len(answer.claims) == 2
    assert verdict.ok
    assert verdict.cited == (1, 3)
    assert verdict.n_claims == 2


def test_verify_flags_invalid_ids_and_uncited_claims():
    _, verdict = verify(_output(claims=[("الف", [1, 7]), ("ب", [])]), 3)

    assert verdict.parsed and not verdict.ok
    assert verdict.invalid_ids == (7,)
    assert verdict.uncited_claims == 1
    assert verdict.cited == (1,)


def test_verify_abstention_rules():
    _, clean = verify(_output(abstain=True), 3)
    assert clean.ok and clean.abstained

    _, with_claims = verify(_output(abstain=True, claims=[("الف", [1])]), 3)
    assert not with_claims.ok and with_claims.problems

    _, empty = verify(_output(abstain=False), 3)
    assert not empty.ok and empty.problems


def test_verify_rejects_malformed_output():
    malformed = [
        "not json",
        '{"abstain": false}',
        '{"abstain": false, "claims": [], "extra": 1}',
        '{"abstain": "maybe", "claims": []}',
    ]
    for text in malformed:
        answer, verdict = verify(text, 3)
        assert answer is None and not verdict.parsed and not verdict.ok


def test_build_messages_numbers_reviews_and_truncates():
    long_text = "الف\n" + "ب" * 700

    messages = build_messages("سؤال؟", [(1, "متن"), (2, long_text)], "SYSTEM")

    assert messages[0].role == "system" and messages[0].content == "SYSTEM"
    user = messages[1].content
    assert user.startswith("Question: سؤال؟")
    assert "[1] متن" in user
    assert "[2] الف | ب" in user
    last_line = user.splitlines()[-1]
    assert last_line.endswith("…")
    assert len(last_line) <= 604


def test_generate_verifies_the_model_output_and_records_usage():
    client = FakeClient([_reply(_output(claims=[("ادعا", [2])]))])

    result = generate(client, "سؤال؟", CONTEXT, "SYSTEM")

    assert result.verdict.ok
    assert result.context_ids == (1001, 1002, 1003)
    assert (result.input_tokens, result.output_tokens, result.latency_s) == (120, 30, 0.4)
    assert cited_comment_ids(result) == [1002]
    assert client.calls[0][1] == {"temperature": 0.0, "max_tokens": 400}


def test_generate_records_llm_failures_without_raising():
    result = generate(FakeClient([PermanentError("down")]), "سؤال؟", CONTEXT, "SYSTEM")

    assert result.error == "PermanentError"
    assert result.answer is None and not result.verdict.ok


def test_render_answer_maps_local_numbers_to_comment_ids():
    cited = generate(FakeClient([_reply(_output(claims=[("ادعا", [1, 3])]))]), "؟", CONTEXT, "S")
    assert render_answer(cited) == "ادعا [1001, 1003]"

    abstained = generate(FakeClient([_reply(_output(abstain=True))]), "؟", CONTEXT, "S")
    assert "اطلاعات کافی" in render_answer(abstained)


def test_load_prompt_reads_a_versioned_file(tmp_path):
    (tmp_path / "v9.txt").write_text("  hello\n", encoding="utf-8")

    assert load_prompt("v9", tmp_path) == "hello"
    assert "abstain" in load_prompt()


def test_response_schema_matches_the_pydantic_model():
    fields = set(GroundedAnswer.model_fields)
    assert set(RESPONSE_SCHEMA["properties"]) == fields
    assert set(RESPONSE_SCHEMA["required"]) == fields
    claim = RESPONSE_SCHEMA["properties"]["claims"]["items"]
    assert set(claim["properties"]) == {"text", "review_ids"}
