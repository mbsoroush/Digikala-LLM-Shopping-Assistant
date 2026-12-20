"""LLM intent router: one of five intents from the message text alone.

A failed call or an unknown label gives None, so evaluation can count failures. The agent
wrapper maps None to "unsupported", the safe fallback that never runs a flow.
"""

from __future__ import annotations

import json
from collections.abc import Callable

from digikala_assistant.graph.agent import INTENTS, Intent
from digikala_assistant.llm.factory import make_inner_client
from digikala_assistant.llm.ledger import AccountingClient, Ledger
from digikala_assistant.llm.retry import RetryingClient
from digikala_assistant.llm.types import RUN_ABORTING, LLMClient, LLMError, Message

MAX_TOKENS = 30
ROUTER_SCHEMA = {
    "type": "object",
    "properties": {"intent": {"type": "string", "enum": list(INTENTS)}},
    "required": ["intent"],
}
SYSTEM = (
    "You route messages sent to a Persian online-shopping assistant. Reply with JSON only.\n"
    "Choose exactly one intent:\n"
    "- review_qa: a question about ONE specific product: its quality, features, size, "
    "compatibility, warranty, durability, smell and so on. Choose this even if you doubt "
    "that customer reviews contain the answer.\n"
    "- compare: asks which of TWO products is better, or how they differ.\n"
    "- search: wants the assistant to find or recommend products of some kind, for example "
    "by price or buyer satisfaction, without asking about one specific product.\n"
    "- analytics: statistics about buyer satisfaction, recommendations or ratings across a "
    "whole product category or its brands, for example which brands buyers like most or "
    "least, what share of buyers do not recommend a category, or the average rating of a "
    "category.\n"
    "- unsupported: anything else: sales figures, returns, complaints, changes over time "
    "(even about satisfaction), order, delivery, discount code or return requests, "
    "greetings, thanks, and questions unrelated to shopping.\n"
    "Judge the meaning of the whole message."
)
EXAMPLES = (
    ("این گوشی باتریش تا شب دووم میاره؟", "review_qa"),
    ("جنس پارچه‌ش چطوره؟ بعد شستن آب نمیره؟", "review_qa"),
    ("کدوم بهتره، این یکی یا اون یکی؟ از نظر دوام", "compare"),
    ("فرقشون چیه؟ کدومشون ارزش خرید بیشتری داره", "compare"),
    ("یه هدفون بی‌سیم ارزون می‌خوام که خریدارا ازش راضی باشن", "search"),
    ("دنبال یه کیف پول چرمی خوب هستم", "search"),
    ("کدوم برندهای دسته لپ‌تاپ بیشترین نارضایتی رو دارن؟", "analytics"),
    ("میانگین نمره رضایت مردم از ماشین لباسشویی چقدره؟", "analytics"),
    ("سفارشم کی می‌رسه؟ کد رهگیری ندارم", "unsupported"),
    ("رضایت مشتریا از گوشی‌ها نسبت به پارسال چقدر تغییر کرده؟", "unsupported"),
)


def router_messages(query: str) -> list[Message]:
    messages = [Message("system", SYSTEM)]
    for text, intent in EXAMPLES:
        answer = json.dumps({"intent": intent})
        messages += [Message("user", text), Message("assistant", answer)]
    messages.append(Message("user", query))
    return messages


def classify_intent(client: LLMClient, query: str) -> Intent | None:
    try:
        response = client.complete(router_messages(query), temperature=0.0, max_tokens=MAX_TOKENS)
        intent = json.loads(response.text).get("intent")
    except RUN_ABORTING:
        raise
    except (LLMError, ValueError, AttributeError):
        return None
    return intent if intent in INTENTS else None


def make_classifier(client: LLMClient) -> Callable[[str], Intent]:
    def classify(query: str) -> Intent:
        return classify_intent(client, query) or "unsupported"

    return classify


def build_router_client(model: str, base_url: str, ledger: Ledger) -> LLMClient:
    think = False if model.startswith("gemma4") else None
    inner = make_inner_client(
        model,
        base_url=base_url,
        response_schema=ROUTER_SCHEMA,
        num_ctx=2048,
        timeout=120.0,
        think=think,
    )
    return RetryingClient(AccountingClient(inner, ledger, task="route"), max_attempts=3)
