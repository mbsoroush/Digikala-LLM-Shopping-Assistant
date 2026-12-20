"""Pick the model provider from the model name: gemini* goes to Gemini, the rest to Ollama."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from digikala_assistant.llm.cache import CachedClient
from digikala_assistant.llm.gemini import GeminiClient
from digikala_assistant.llm.ollama import OllamaClient
from digikala_assistant.llm.types import LLMClient


def make_inner_client(
    model: str,
    *,
    base_url: str = "http://localhost:11434",
    response_schema: dict[str, Any] | None = None,
    timeout: float = 120.0,
    num_ctx: int | None = None,
    think: bool | None = None,
) -> LLMClient:
    if not model.startswith("gemini"):
        return OllamaClient(
            model,
            base_url=base_url,
            response_schema=response_schema,
            timeout=timeout,
            num_ctx=num_ctx,
            think=think,
        )
    load_dotenv()
    budget = os.environ.get("GEMINI_THINKING_BUDGET")
    client = GeminiClient(
        model,
        response_schema=response_schema,
        timeout=timeout,
        thinking_budget=int(budget) if budget not in (None, "") else None,
        thinking_level=os.environ.get("GEMINI_THINKING_LEVEL") or None,
        min_interval=float(os.environ.get("GEMINI_MIN_INTERVAL_S") or 0),
    )
    return CachedClient(client, Path(os.environ.get("LLM_CACHE_DIR", ".cache/llm")))
