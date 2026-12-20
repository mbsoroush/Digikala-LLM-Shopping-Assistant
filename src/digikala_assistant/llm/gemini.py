"""Gemini client on the google-genai SDK, behind the provider-independent LLMClient interface.

Two behaviors matter for short structured replies. On thinking models the output-token limit
includes thinking tokens, so a margin is added to the caller's limit and thinking can be
limited. The schema is cleaned of keys the API does not accept. A 429 becomes RateLimitError
(with the server's retry delay when given) or QuotaExceededError for a daily limit.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Sequence
from typing import Any

from digikala_assistant.llm.types import (
    LLMResponse,
    Message,
    PermanentError,
    QuotaExceededError,
    RateLimitError,
    TransientError,
    Usage,
)

TRANSIENT_CODES = {408, 500, 502, 503, 504}
NETWORK_ERRORS = {
    "ReadTimeout",
    "ConnectTimeout",
    "ConnectError",
    "RemoteProtocolError",
    "WriteTimeout",
    "PoolTimeout",
    "TimeoutException",
}
UNSUPPORTED_KEYS = {"title", "additionalProperties", "default", "examples", "$schema", "$defs"}


def sanitize_schema(node: Any, in_properties: bool = False) -> Any:
    """Drop JSON Schema keys the Gemini API does not accept. Property names are kept."""
    if isinstance(node, list):
        return [sanitize_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node and not in_properties:
        raise ValueError("schemas with $ref are not supported; inline the definition")
    cleaned: dict[str, Any] = {}
    for key, value in node.items():
        if not in_properties and key in UNSUPPORTED_KEYS:
            continue
        cleaned[key] = sanitize_schema(
            value, in_properties=key == "properties" and not in_properties
        )
    return cleaned


class GeminiClient:
    def __init__(
        self,
        model: str,
        *,
        response_schema: dict[str, Any] | None = None,
        timeout: float = 60.0,
        thinking_budget: int | None = None,
        thinking_level: str | None = None,
        output_margin: int = 1024,
        min_interval: float = 0.0,
        api_key: str | None = None,
        transport: Any = None,
    ) -> None:
        self.model = model
        self.response_schema = (
            sanitize_schema(response_schema) if response_schema is not None else None
        )
        self.timeout = timeout
        self.thinking_budget = thinking_budget
        self.thinking_level = thinking_level
        self.output_margin = output_margin
        self.min_interval = min_interval
        self._last = 0.0
        self._api_key = api_key
        self._transport = transport
        self._sdk_client: Any = None

    @property
    def cache_identity(self) -> dict[str, Any]:
        return {
            "client": "gemini",
            "model": self.model,
            "schema": self.response_schema,
            "thinking_budget": self.thinking_budget,
            "thinking_level": self.thinking_level,
            "output_margin": self.output_margin,
        }

    def _transport_or_create(self) -> Any:
        if self._transport is None:
            key = self._api_key or os.environ.get("GEMINI_API_KEY")
            if not key:
                raise PermanentError("GEMINI_API_KEY is not set")
            from google import genai

            self._sdk_client = genai.Client(api_key=key)
            self._transport = self._sdk_client.models
        return self._transport

    def _config(
        self, system: str | None, temperature: float, max_tokens: int, json_mode: bool
    ) -> dict[str, Any]:
        config: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_tokens + self.output_margin,
        }
        if system:
            config["system_instruction"] = system
        if self.response_schema is not None:
            config["response_mime_type"] = "application/json"
            config["response_schema"] = self.response_schema
        elif json_mode:
            config["response_mime_type"] = "application/json"
        thinking: dict[str, Any] = {}
        if self.thinking_budget is not None:
            thinking["thinking_budget"] = self.thinking_budget
        if self.thinking_level is not None:
            thinking["thinking_level"] = self.thinking_level
        if thinking:
            config["thinking_config"] = thinking
        if self.timeout:
            config["http_options"] = {"timeout": int(self.timeout * 1000)}
        return config

    @staticmethod
    def _translate(exc: Exception) -> Exception:
        code = getattr(exc, "code", None)
        detail = f"{getattr(exc, 'details', '')} {exc}"
        if code == 429:
            if re.search(r"per\s*day", detail, re.IGNORECASE):
                return QuotaExceededError("daily quota exhausted")
            match = re.search(r"retryDelay\W+(\d+(?:\.\d+)?)s", detail)
            return RateLimitError("rate limited", float(match.group(1)) if match else None)
        if isinstance(code, int):
            if code in TRANSIENT_CODES:
                return TransientError(f"gemini http {code}")
            return PermanentError(f"gemini http {code}: {str(exc)[:200]}")
        if isinstance(exc, (TimeoutError, ConnectionError)) or type(exc).__name__ in NETWORK_ERRORS:
            return TransientError(f"gemini unreachable: {type(exc).__name__}")
        return PermanentError(f"{type(exc).__name__}: {str(exc)[:200]}")

    def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        system = "\n\n".join(m.content for m in messages if m.role == "system") or None
        contents = [
            {"role": "user" if m.role == "user" else "model", "parts": [{"text": m.content}]}
            for m in messages
            if m.role != "system"
        ]
        config = self._config(system, temperature, max_tokens, json_mode)
        transport = self._transport_or_create()
        if self.min_interval:
            wait = self._last + self.min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
        start = time.perf_counter()
        try:
            response = transport.generate_content(
                model=self.model, contents=contents, config=config
            )
        except Exception as exc:
            raise self._translate(exc) from exc
        latency = time.perf_counter() - start
        text = getattr(response, "text", None)
        if not text:
            raise TransientError("empty model response")
        meta = getattr(response, "usage_metadata", None)
        thoughts = getattr(meta, "thoughts_token_count", 0) or 0
        usage = Usage(
            input_tokens=int(getattr(meta, "prompt_token_count", 0) or 0),
            output_tokens=int(getattr(meta, "candidates_token_count", 0) or 0) + int(thoughts),
        )
        return LLMResponse(text=text, model=self.model, usage=usage, latency_s=round(latency, 4))
