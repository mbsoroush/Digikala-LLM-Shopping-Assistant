"""Scripted client for deterministic tests: no network, no randomness."""

from __future__ import annotations

from collections.abc import Sequence

from digikala_assistant.llm.types import LLMResponse, Message


class FakeClient:
    def __init__(self, script: Sequence[LLMResponse | Exception]) -> None:
        self._script = list(script)
        self.calls: list[tuple[list[Message], dict]] = []

    def complete(self, messages: Sequence[Message], **kwargs) -> LLMResponse:
        self.calls.append((list(messages), kwargs))
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
