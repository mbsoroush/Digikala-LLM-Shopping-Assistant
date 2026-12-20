"""Pick the kind of category analytics question and the category from a message.

The category is chosen from the BM25 top candidates, as in product search. A failed call or
an invalid reply gives None. Kind "none" means a statistic the tools cannot compute.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from digikala_assistant.llm.factory import make_inner_client
from digikala_assistant.llm.ledger import AccountingClient, Ledger
from digikala_assistant.llm.retry import RetryingClient
from digikala_assistant.llm.types import RUN_ABORTING, LLMClient, LLMError, Message

MAX_TOKENS = 80
SYSTEM = (
    "You read a Persian question about the buyers of one product category. "
    "Reply with JSON only.\n"
    "Fields:\n"
    "- kind: top_brands if the user asks which brands buyers like most or are most "
    "satisfied with. low_recommend_products if the user asks which products have many "
    "reviews but a low share of buyers who recommend them. not_recommended_share if the "
    "user asks what percentage of buyers did not recommend the category. none for any "
    "other question, including lowest-rated brands, average ratings, sales, or anything "
    "unrelated to buyer recommendations.\n"
    "- category: copy exactly one name from the list that matches the product category in "
    "the question. Use an empty string if no listed category fits."
)
KETTLES = ("کتری برقی", "قهوه ساز", "چای ساز")
EXAMPLES = (
    (KETTLES, "تو دسته کتری برقی مردم از کدوم برندا بیشتر راضی بودن؟", ("top_brands", "کتری برقی")),
    (
        ("پد موس", "ماوس", "کیبورد"),
        "چند درصد از خریدارای ماوس خریدشونو پیشنهاد نکردن؟",
        ("not_recommended_share", "ماوس"),
    ),
    (
        ("ماسک صورت", "کرم دست", "ژل شستشوی صورت"),
        "کدوم ماسک صورتا نظر زیاد دارن ولی کمتر کسی پیشنهادشون داده؟",
        ("low_recommend_products", "ماسک صورت"),
    ),
    (KETTLES, "بدترین برندای قهوه ساز کدوماست؟", ("none", "قهوه ساز")),
    (KETTLES, "پایتخت ایران کجاست؟", ("none", "")),
)


class AnalyticsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["top_brands", "low_recommend_products", "not_recommended_share", "none"]
    category: str


def format_prompt(query: str, candidates: Sequence[str]) -> str:
    listing = "\n".join(f"- {name}" for name in candidates)
    return f"Categories:\n{listing}\n\nQuestion: {query}"


def extract_messages(query: str, candidates: Sequence[str]) -> list[Message]:
    messages = [Message("system", SYSTEM)]
    for example_candidates, text, (kind, category) in EXAMPLES:
        answer = AnalyticsRequest(kind=kind, category=category).model_dump_json()
        messages += [
            Message("user", format_prompt(text, example_candidates)),
            Message("assistant", answer),
        ]
    messages.append(Message("user", format_prompt(query, candidates)))
    return messages


def make_extractor(
    client: LLMClient, rank: Callable[[str, int], list[str]], n_candidates: int = 10
) -> Callable[[str], AnalyticsRequest | None]:
    def extract(query: str) -> AnalyticsRequest | None:
        messages = extract_messages(query, rank(query, n_candidates))
        try:
            response = client.complete(messages, temperature=0.0, max_tokens=MAX_TOKENS)
            return AnalyticsRequest.model_validate_json(response.text)
        except RUN_ABORTING:
            raise
        except (LLMError, ValueError):
            return None

    return extract


def build_analytics_client(model: str, base_url: str, ledger: Ledger) -> LLMClient:
    think = False if model.startswith("gemma4") else None
    inner = make_inner_client(
        model,
        base_url=base_url,
        response_schema=AnalyticsRequest.model_json_schema(),
        num_ctx=2048,
        timeout=120.0,
        think=think,
    )
    accounted = AccountingClient(inner, ledger, task="analytics")
    return RetryingClient(accounted, max_attempts=3, base_delay=1.0)
