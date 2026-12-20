import time
from types import SimpleNamespace

import pytest

from digikala_assistant.analytics.extract import make_extractor
from digikala_assistant.evaluation.extraction import CategoryIndex
from digikala_assistant.evaluation.extraction_llm import make_predictor
from digikala_assistant.generation.grounded import generate
from digikala_assistant.graph.router import classify_intent
from digikala_assistant.llm.fake import FakeClient
from digikala_assistant.llm.gemini import GeminiClient
from digikala_assistant.llm.types import LLMError, Message, QuotaExceededError, RateLimitError

ABORTING = (QuotaExceededError("daily"), RateLimitError("slow", 5.0))


@pytest.mark.parametrize("error", ABORTING)
def test_every_flow_lets_quota_and_rate_limit_errors_stop_the_run(error):
    index = CategoryIndex(["الف", "ب"])
    with pytest.raises(type(error)):
        generate(FakeClient([error]), "q", [(1, "text")], "prompt")
    with pytest.raises(type(error)):
        make_predictor(FakeClient([error]), "free", index)("q")
    with pytest.raises(type(error)):
        classify_intent(FakeClient([error]), "q")
    with pytest.raises(type(error)):
        make_extractor(FakeClient([error]), lambda query, k: ["الف"])("q")


def test_other_model_failures_still_count_as_failed_answers():
    index = CategoryIndex(["الف", "ب"])
    generation = generate(FakeClient([LLMError("down")]), "q", [(1, "text")], "prompt")
    assert generation.error == "LLMError" and not generation.verdict.ok
    assert make_predictor(FakeClient([LLMError("down")]), "free", index)("q") is None
    assert classify_intent(FakeClient([LLMError("down")]), "q") is None
    assert make_extractor(FakeClient([LLMError("down")]), lambda query, k: [])("q") is None


class Transport:
    def generate_content(self, *, model, contents, config):
        return SimpleNamespace(text="{}", usage_metadata=None)


def test_hosted_requests_are_spaced_by_the_minimum_interval():
    client = GeminiClient("m", transport=Transport(), min_interval=0.2)
    start = time.monotonic()
    client.complete([Message("user", "u")])
    client.complete([Message("user", "u")])
    assert time.monotonic() - start >= 0.19
