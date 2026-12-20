"""Provider-independent types for LLM calls."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class Message:
    role: Role
    content: str


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    usage: Usage
    latency_s: float


class LLMError(Exception):
    """Base class for provider-independent LLM failures."""


class TransientError(LLMError):
    """A failure worth retrying (timeout, 5xx, dropped connection)."""


class RateLimitError(TransientError):
    """The provider asked us to slow down; may carry a retry hint in seconds."""

    def __init__(self, message: str = "rate limited", retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class QuotaExceededError(LLMError):
    """A daily or periodic quota is exhausted. Do not retry; resume later."""


class PermanentError(LLMError):
    """A failure retrying cannot fix (bad request, auth, unsupported feature)."""


class LLMClient(Protocol):
    def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse: ...


# Errors that must stop an evaluation run instead of counting as a wrong answer.
RUN_ABORTING = (RateLimitError, QuotaExceededError)
