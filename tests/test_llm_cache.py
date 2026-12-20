import pytest

from digikala_assistant.llm.cache import CachedClient
from digikala_assistant.llm.types import LLMResponse, Message, TransientError, Usage

MESSAGES = [Message("system", "S"), Message("user", "سلام")]


class Counting:
    def __init__(self, identity="a", failures=0):
        self.cache_identity = {"id": identity}
        self.calls = 0
        self.failures = failures

    def complete(self, messages, **kwargs):
        self.calls += 1
        if self.failures:
            self.failures -= 1
            raise TransientError("down")
        return LLMResponse("ok", "m", Usage(3, 4), 0.5)


def test_a_repeated_request_is_served_from_disk_even_by_a_new_client(tmp_path):
    inner = Counting()
    first = CachedClient(inner, tmp_path).complete(MESSAGES)
    second = CachedClient(inner, tmp_path).complete(MESSAGES)
    assert inner.calls == 1
    assert (second.text, second.usage, second.latency_s) == (first.text, first.usage, 0.5)


def test_any_change_in_the_request_or_client_is_a_miss(tmp_path):
    inner = Counting()
    cached = CachedClient(inner, tmp_path)
    cached.complete(MESSAGES)
    cached.complete(MESSAGES, temperature=0.5)
    cached.complete(MESSAGES, max_tokens=5)
    cached.complete([*MESSAGES, Message("user", "x")])
    CachedClient(Counting("b"), tmp_path).complete(MESSAGES)
    assert inner.calls == 4


def test_failures_are_not_cached(tmp_path):
    inner = Counting(failures=1)
    cached = CachedClient(inner, tmp_path)
    with pytest.raises(TransientError):
        cached.complete(MESSAGES)
    assert cached.complete(MESSAGES).text == "ok"
    assert (inner.calls, cached.hits, cached.misses) == (2, 0, 1)


def test_a_corrupt_entry_is_recomputed(tmp_path):
    inner = Counting()
    cached = CachedClient(inner, tmp_path)
    cached.complete(MESSAGES)
    for path in tmp_path.rglob("*.json"):
        path.write_text("{broken", encoding="utf-8")
    assert cached.complete(MESSAGES).text == "ok" and inner.calls == 2
