"""Ollama chat client behind the provider-independent LLMClient interface.

Talks to a local Ollama server over HTTP using only the standard library. A JSON schema
passed as response_schema constrains the reply format. Requests bypass system proxies,
because the server is local.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any

from digikala_assistant.llm.types import (
    LLMResponse,
    Message,
    PermanentError,
    TransientError,
    Usage,
)


class OllamaClient:
    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://localhost:11434",
        response_schema: dict[str, Any] | None = None,
        timeout: float = 120.0,
        num_ctx: int | None = None,
        think: bool | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.response_schema = response_schema
        self.timeout = timeout
        self.num_ctx = num_ctx
        self.think = think
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _payload(
        self,
        messages: Sequence[Message],
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> dict[str, Any]:
        options: dict[str, Any] = {"temperature": temperature, "num_predict": max_tokens}
        if self.num_ctx is not None:
            options["num_ctx"] = self.num_ctx
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": options,
        }
        if self.response_schema is not None:
            payload["format"] = self.response_schema
        elif json_mode:
            payload["format"] = "json"
        if self.think is not None:
            payload["think"] = self.think
        return payload

    def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        body = json.dumps(
            self._payload(messages, temperature, max_tokens, json_mode), ensure_ascii=False
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        start = time.perf_counter()
        try:
            with self._opener.open(request, timeout=self.timeout) as handle:
                data = json.loads(handle.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429 or exc.code >= 500:
                raise TransientError(f"ollama http {exc.code}") from exc
            raise PermanentError(f"ollama http {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise TransientError(f"ollama unreachable: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise PermanentError("ollama returned invalid JSON") from exc
        latency = time.perf_counter() - start
        try:
            text = data["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise PermanentError("ollama reply has no message content") from exc
        usage = Usage(
            input_tokens=int(data.get("prompt_eval_count", 0)),
            output_tokens=int(data.get("eval_count", 0)),
        )
        return LLMResponse(text=text, model=self.model, usage=usage, latency_s=round(latency, 4))
