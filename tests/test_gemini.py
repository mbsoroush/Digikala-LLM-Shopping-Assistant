from types import SimpleNamespace

import pytest

from digikala_assistant.llm.cache import CachedClient
from digikala_assistant.llm.factory import make_inner_client
from digikala_assistant.llm.gemini import GeminiClient, sanitize_schema
from digikala_assistant.llm.ollama import OllamaClient
from digikala_assistant.llm.types import (
    Message,
    PermanentError,
    QuotaExceededError,
    RateLimitError,
    TransientError,
)


class ApiError(Exception):
    def __init__(self, code: int, details: str = "") -> None:
        super().__init__(f"{code} error")
        self.code = code
        self.details = details


class FakeTransport:
    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.calls = reply, error, []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.error:
            raise self.error
        return self.reply


def _reply(text="{}", prompt=10, candidates=4, thoughts=0):
    usage = SimpleNamespace(
        prompt_token_count=prompt, candidates_token_count=candidates, thoughts_token_count=thoughts
    )
    return SimpleNamespace(text=text, usage_metadata=usage)


MESSAGES = [
    Message("system", "S"),
    Message("user", "u1"),
    Message("assistant", "a1"),
    Message("user", "u2"),
]


def test_messages_become_contents_and_system_instruction():
    transport = FakeTransport(_reply())
    GeminiClient("m", transport=transport).complete(MESSAGES, temperature=0.2, max_tokens=100)
    call = transport.calls[0]
    assert call["contents"] == [
        {"role": "user", "parts": [{"text": "u1"}]},
        {"role": "model", "parts": [{"text": "a1"}]},
        {"role": "user", "parts": [{"text": "u2"}]},
    ]
    assert call["config"]["system_instruction"] == "S"
    assert call["config"]["temperature"] == 0.2
    assert call["config"]["max_output_tokens"] == 100 + 1024


def test_schema_thinking_and_timeout_go_into_the_config():
    schema = {"type": "object", "additionalProperties": False, "title": "T", "properties": {}}
    transport = FakeTransport(_reply())
    client = GeminiClient(
        "m", response_schema=schema, thinking_budget=0, timeout=30, transport=transport
    )
    client.complete(MESSAGES)
    config = transport.calls[0]["config"]
    assert config["response_mime_type"] == "application/json"
    assert config["response_schema"] == {"type": "object", "properties": {}}
    assert config["thinking_config"] == {"thinking_budget": 0}
    assert config["http_options"] == {"timeout": 30000}
    level = GeminiClient("m", thinking_level="low", transport=transport)
    level.complete(MESSAGES)
    assert transport.calls[1]["config"]["thinking_config"] == {"thinking_level": "low"}


def test_usage_counts_thinking_tokens_as_output():
    transport = FakeTransport(_reply(prompt=10, candidates=4, thoughts=6))
    reply = GeminiClient("m", transport=transport).complete(MESSAGES)
    assert (reply.usage.input_tokens, reply.usage.output_tokens) == (10, 10)


def test_sanitize_keeps_property_names_and_rejects_refs():
    schema = {
        "type": "object",
        "title": "X",
        "properties": {"title": {"type": "string", "title": "T"}, "kind": {"enum": ["a"]}},
        "required": ["title"],
    }
    assert sanitize_schema(schema) == {
        "type": "object",
        "properties": {"title": {"type": "string"}, "kind": {"enum": ["a"]}},
        "required": ["title"],
    }
    with pytest.raises(ValueError):
        sanitize_schema({"properties": {"a": {"$ref": "#/$defs/A"}}})


def test_errors_are_mapped_to_the_project_error_types():
    def failure(error):
        return GeminiClient("m", transport=FakeTransport(error=error)).complete(MESSAGES)

    with pytest.raises(RateLimitError) as limited:
        failure(ApiError(429, "retryDelay': '30s'"))
    assert limited.value.retry_after == 30.0
    with pytest.raises(QuotaExceededError):
        failure(ApiError(429, "quota exceeded for GenerateRequestsPerDayPerProject"))
    with pytest.raises(TransientError):
        failure(ApiError(503))
    with pytest.raises(PermanentError):
        failure(ApiError(400))
    with pytest.raises(PermanentError):
        failure(ValueError("bad config"))


def test_empty_reply_is_transient():
    transport = FakeTransport(SimpleNamespace(text="", usage_metadata=None))
    with pytest.raises(TransientError):
        GeminiClient("m", transport=transport).complete(MESSAGES)


def test_missing_key_is_a_permanent_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(PermanentError):
        GeminiClient("m").complete(MESSAGES)


def test_factory_chooses_the_provider_from_the_model_name(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("GEMINI_THINKING_BUDGET", "0")
    assert isinstance(make_inner_client("gemma4:12b"), OllamaClient)
    hosted = make_inner_client("gemini-3.5-flash")
    assert isinstance(hosted, CachedClient) and isinstance(hosted.inner, GeminiClient)
    assert hosted.inner.thinking_budget == 0


def test_the_sdk_client_is_kept_alive_while_the_wrapper_exists(monkeypatch):
    import google.genai as genai

    created = []

    class FakeSdk:
        def __init__(self, api_key):
            self.models = FakeTransport(_reply())
            created.append(self)

    monkeypatch.setattr(genai, "Client", FakeSdk)
    client = GeminiClient("m", api_key="k")
    client.complete(MESSAGES)
    assert client._sdk_client is created[0]
