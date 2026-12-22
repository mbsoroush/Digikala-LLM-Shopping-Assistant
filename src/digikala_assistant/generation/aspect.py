"""Turn a comparison question into one question per product about the same aspect.

A single product's reviews cannot answer "which one is better", so each side is asked about
the aspect the shopper named. A message that names no aspect gets an empty aspect, and the
caller asks the shopper for one. A failed call or invalid reply gives None.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

from digikala_assistant.llm.factory import make_inner_client
from digikala_assistant.llm.ledger import AccountingClient, Ledger
from digikala_assistant.llm.retry import RetryingClient
from digikala_assistant.llm.types import RUN_ABORTING, LLMClient, LLMError, Message

MAX_TOKENS = 120
SYSTEM = (
    "You read a Persian message in which a shopper asks which of two products is better. "
    "Reply with JSON only.\n"
    "Fields:\n"
    "- aspect: the quality the shopper asks about (for example quality, durability, battery "
    "life, size, comfort), as a short Persian noun phrase. If the message names several "
    "aspects, name all of them, joined with the word و. Use an empty string if the message "
    "names no specific aspect: asking which one is better, which one to buy, or what the "
    "difference is does not name an aspect.\n"
    "- question: one Persian question about that aspect, or all of those aspects, of ONE "
    "product, with no comparison in it, so that it can be put to each product's reviews "
    "separately. Use an empty string if aspect is empty."
)
EXAMPLES = (
    ("کدومشون از نظر کیفیت بهتره؟", ("کیفیت", "کیفیت این محصول چطوره؟")),
    ("باتریش کدوم بیشتر دووم میاره؟", ("دوام باتری", "باتری این محصول چقدر دوام میاره؟")),
    (
        "کدومشون برای استفاده طولانی راحت‌تره؟",
        ("راحتی", "این محصول برای استفاده طولانی چقدر راحته؟"),
    ),
    (
        "کدومشون هم سبک‌تره هم دوام بیشتری داره؟",
        ("وزن و دوام", "این محصول چقدر سبک است و چقدر دوام دارد؟"),
    ),
    ("چه فرقی با هم دارن؟", ("", "")),
    ("کدومشون بهتره؟", ("", "")),
    ("کدومو بخرم؟", ("", "")),
)


class AspectReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    aspect: str
    question: str


@dataclass(frozen=True)
class AspectQuestion:
    aspect: str
    question: str


def aspect_messages(query: str) -> list[Message]:
    messages = [Message("system", SYSTEM)]
    for text, (aspect, question) in EXAMPLES:
        answer = AspectReply(aspect=aspect, question=question).model_dump_json()
        messages += [Message("user", text), Message("assistant", answer)]
    messages.append(Message("user", query))
    return messages


def make_aspect_rewriter(client: LLMClient) -> Callable[[str], AspectQuestion | None]:
    def rewrite(query: str) -> AspectQuestion | None:
        try:
            response = client.complete(
                aspect_messages(query), temperature=0.0, max_tokens=MAX_TOKENS
            )
            reply = AspectReply.model_validate_json(response.text)
        except RUN_ABORTING:
            raise
        except (LLMError, ValueError):
            return None
        return AspectQuestion(reply.aspect.strip(), reply.question.strip())

    return rewrite


def build_aspect_client(model: str, base_url: str, ledger: Ledger) -> LLMClient:
    think = False if model.startswith("gemma4") else None
    inner = make_inner_client(
        model,
        base_url=base_url,
        response_schema=AspectReply.model_json_schema(),
        num_ctx=2048,
        timeout=120.0,
        think=think,
    )
    accounted = AccountingClient(inner, ledger, task="aspect")
    return RetryingClient(accounted, max_attempts=3, base_delay=1.0)
