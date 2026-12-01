"""Retry wrapper with exponential backoff and jitter for transient LLM errors.

Intended wrapping order: RetryingClient(AccountingClient(provider)). Every attempt
is then logged, which matches how providers count requests against quotas.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Sequence

from digikala_assistant.llm.types import LLMClient, LLMResponse, Message, TransientError


class RetryingClient:
    def __init__(
        self,
        inner: LLMClient,
        *,
        max_attempts: int = 5,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self.inner = inner
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self._sleep = sleep
        self._rng = rng

    def _backoff(self, attempt: int) -> float:
        ceiling = min(self.max_delay, self.base_delay * 2 ** (attempt - 1))
        return ceiling * (0.5 + self._rng() / 2)

    def complete(self, messages: Sequence[Message], **kwargs) -> LLMResponse:
        attempt = 0
        while True:
            attempt += 1
            try:
                return self.inner.complete(messages, **kwargs)
            except TransientError as exc:
                if attempt >= self.max_attempts:
                    raise
                hint = getattr(exc, "retry_after", None)
                delay = hint if hint is not None else self._backoff(attempt)
                self._sleep(min(delay, self.max_delay))
