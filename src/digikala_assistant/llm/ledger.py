"""Request ledger: every LLM attempt with tokens, latency, and cost, stored as JSONL."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from digikala_assistant.llm.types import LLMClient, LLMError, LLMResponse, Message, Usage


@dataclass(frozen=True)
class Pricing:
    """Price per million tokens. Free tiers use 0, or an equivalent paid price."""

    input_per_million: float = 0.0
    output_per_million: float = 0.0

    def cost(self, usage: Usage) -> float:
        return (
            usage.input_tokens * self.input_per_million
            + usage.output_tokens * self.output_per_million
        ) / 1_000_000


def _percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    index = max(0, math.ceil(fraction * len(sorted_values)) - 1)
    return sorted_values[index]


class Ledger:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.records: list[dict] = []
        if path is not None and path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.records.append(json.loads(line))

    def record(self, **fields) -> None:
        entry = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), **fields}
        self.records.append(entry)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def summary(self) -> dict[str, dict[str, float]]:
        groups: dict[str, list[dict]] = {}
        for entry in self.records:
            groups.setdefault(entry["task"], []).append(entry)
        result: dict[str, dict[str, float]] = {}
        for task, entries in sorted(groups.items()):
            latencies = sorted(e["latency_s"] for e in entries if e["ok"])
            result[task] = {
                "requests": len(entries),
                "errors": sum(1 for e in entries if not e["ok"]),
                "input_tokens": sum(e["input_tokens"] for e in entries),
                "output_tokens": sum(e["output_tokens"] for e in entries),
                "cost_usd": round(sum(e["cost_usd"] for e in entries), 6),
                "latency_p50_s": _percentile(latencies, 0.5),
                "latency_p95_s": _percentile(latencies, 0.95),
            }
        return result


class AccountingClient:
    """Logs every attempt to the ledger, failures included, then re-raises errors."""

    def __init__(
        self,
        inner: LLMClient,
        ledger: Ledger,
        *,
        task: str,
        pricing: Pricing | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.inner = inner
        self.ledger = ledger
        self.task = task
        self.pricing = pricing or Pricing()
        self._clock = clock

    def complete(self, messages: Sequence[Message], **kwargs) -> LLMResponse:
        start = self._clock()
        try:
            response = self.inner.complete(messages, **kwargs)
        except LLMError as exc:
            self.ledger.record(
                task=self.task,
                model=None,
                ok=False,
                error=type(exc).__name__,
                latency_s=round(self._clock() - start, 4),
                input_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
            )
            raise
        self.ledger.record(
            task=self.task,
            model=response.model,
            ok=True,
            error=None,
            latency_s=response.latency_s,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cost_usd=self.pricing.cost(response.usage),
        )
        return response
