"""Probe which Gemini models answer with this project's real schemas.

Usage (from the repository root, with GEMINI_API_KEY in .env):
    uv run python scripts/probe_gemini.py gemini-3.5-flash gemini-3.1-flash-lite

Each model gets two requests: an intent routing request (small enum schema) and a grounded
review answer (nested schema). It prints the reply, latency and tokens, including thinking
tokens, so you can see whether the output limit or the schema is a problem before any run.
"""

import json
import sys

from dotenv import load_dotenv

from digikala_assistant.generation.grounded import (
    RESPONSE_SCHEMA,
    build_messages,
    load_prompt,
)
from digikala_assistant.graph.router import ROUTER_SCHEMA, router_messages
from digikala_assistant.llm.gemini import GeminiClient
from digikala_assistant.llm.types import LLMError

REVIEWS = [(1, "بسته‌بندی عالی بود"), (2, "خیلی زود رسید و سالم بود")]


def main() -> None:
    load_dotenv()
    models = sys.argv[1:]
    if not models:
        raise SystemExit("usage: probe_gemini.py MODEL [MODEL ...]")
    for model in models:
        checks = (
            (
                "route",
                ROUTER_SCHEMA,
                router_messages("کدوم برندای لپ‌تاپ کمترین رضایت رو دارن؟"),
                30,
            ),
            (
                "answer",
                RESPONSE_SCHEMA,
                build_messages("گارانتی دارد؟", REVIEWS, load_prompt()),
                400,
            ),
        )
        for name, schema, messages, limit in checks:
            client = GeminiClient(model, response_schema=schema)
            try:
                reply = client.complete(messages, max_tokens=limit)
                json.loads(reply.text)
                status = f"ok {reply.latency_s:.1f}s tokens in/out {reply.usage.input_tokens}"
                status += f"/{reply.usage.output_tokens} | {reply.text[:80]}"
            except (LLMError, ValueError) as error:
                status = f"FAILED {type(error).__name__}: {str(error)[:120]}"
            print(f"{model:28} {name:7} {status}")


if __name__ == "__main__":
    main()
