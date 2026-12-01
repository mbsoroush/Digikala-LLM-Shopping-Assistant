import pytest

from digikala_assistant.llm.fake import FakeClient
from digikala_assistant.llm.ledger import AccountingClient, Ledger, Pricing
from digikala_assistant.llm.retry import RetryingClient
from digikala_assistant.llm.types import (
    LLMResponse,
    Message,
    PermanentError,
    QuotaExceededError,
    RateLimitError,
    TransientError,
    Usage,
)

PROMPT = [Message("user", "سلام")]


def _response(text="ok", input_tokens=10, output_tokens=5, latency=0.1):
    return LLMResponse(text, "fake", Usage(input_tokens, output_tokens), latency)


def test_retry_recovers_after_transient_errors():
    sleeps = []
    script = [TransientError("boom"), RateLimitError(retry_after=2.0), _response("done")]
    inner = FakeClient(script)
    client = RetryingClient(inner, max_attempts=4, sleep=sleeps.append, rng=lambda: 0.0)

    assert client.complete(PROMPT).text == "done"
    assert sleeps == [0.5, 2.0]
    assert len(inner.calls) == 3


def test_retry_gives_up_after_max_attempts():
    inner = FakeClient([TransientError("a"), TransientError("b")])
    client = RetryingClient(inner, max_attempts=2, sleep=lambda seconds: None)

    with pytest.raises(TransientError):
        client.complete(PROMPT)
    assert len(inner.calls) == 2


@pytest.mark.parametrize("error", [QuotaExceededError("daily"), PermanentError("bad")])
def test_quota_and_permanent_errors_are_not_retried(error):
    inner = FakeClient([error, _response()])
    client = RetryingClient(inner, sleep=lambda seconds: None)

    with pytest.raises(type(error)):
        client.complete(PROMPT)
    assert len(inner.calls) == 1


def test_accounting_records_success_and_failure(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = Ledger(path)
    first = _response(input_tokens=1000, output_tokens=500, latency=0.2)
    inner = FakeClient([first, RateLimitError()])
    client = AccountingClient(inner, ledger, task="qa", pricing=Pricing(1.0, 2.0))

    client.complete(PROMPT)
    with pytest.raises(RateLimitError):
        client.complete(PROMPT)

    stats = ledger.summary()["qa"]
    assert stats["requests"] == 2
    assert stats["errors"] == 1
    assert stats["input_tokens"] == 1000
    assert stats["output_tokens"] == 500
    assert stats["cost_usd"] == pytest.approx(0.002)

    reloaded = Ledger(path)
    assert len(reloaded.records) == 2
    assert reloaded.records[1]["error"] == "RateLimitError"


def test_retrying_over_accounting_logs_every_attempt():
    ledger = Ledger()
    inner = FakeClient([TransientError("x"), _response()])
    accounted = AccountingClient(inner, ledger, task="t")
    client = RetryingClient(accounted, sleep=lambda seconds: None, rng=lambda: 0.0)

    client.complete(PROMPT)

    assert ledger.summary()["t"]["requests"] == 2
    assert ledger.summary()["t"]["errors"] == 1


def test_latency_percentiles():
    ledger = Ledger()
    for latency in (0.1, 0.2, 0.3, 0.4):
        ledger.record(
            task="t",
            ok=True,
            latency_s=latency,
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.0,
        )

    stats = ledger.summary()["t"]
    assert stats["latency_p50_s"] == 0.2
    assert stats["latency_p95_s"] == 0.4
