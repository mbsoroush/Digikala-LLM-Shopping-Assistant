"""On-disk cache of model replies, so a run that stops can resume without paying twice.

Only successful replies are stored. The key covers everything that shapes a reply: the
client's identity (model, schema, thinking settings), the messages and the sampling
settings. The stored latency and token counts are those of the original call.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from digikala_assistant.llm.types import LLMClient, LLMResponse, Message, Usage


class CachedClient:
    def __init__(self, inner: LLMClient, directory: Path) -> None:
        self.inner = inner
        self.directory = Path(directory)
        self.hits = 0
        self.misses = 0

    def _key(
        self, messages: Sequence[Message], temperature: float, max_tokens: int, json_mode: bool
    ) -> str:
        identity = getattr(self.inner, "cache_identity", {"client": type(self.inner).__name__})
        payload = {
            "identity": identity,
            "messages": [[m.role, m.content] for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "json_mode": json_mode,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        key = self._key(messages, temperature, max_tokens, json_mode)
        path = self.directory / key[:2] / f"{key}.json"
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                response = LLMResponse(
                    text=data["text"],
                    model=data["model"],
                    usage=Usage(data["input_tokens"], data["output_tokens"]),
                    latency_s=data["latency_s"],
                )
            except (ValueError, KeyError):
                pass  # a corrupt entry is recomputed
            else:
                self.hits += 1
                return response
        response = self.inner.complete(
            messages, temperature=temperature, max_tokens=max_tokens, json_mode=json_mode
        )
        self.misses += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "text": response.text,
            "model": response.model,
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "latency_s": response.latency_s,
        }
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)
        return response
