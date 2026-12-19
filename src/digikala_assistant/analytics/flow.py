"""Category analytics from a message: extract the question, run the tool, narrate."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

from digikala_assistant.analytics.categories import (
    MESSAGES,
    AnalyticsResult,
    CategoryAnalytics,
    render_analytics,
)
from digikala_assistant.analytics.extract import AnalyticsRequest

FAILED = "درخواست قابل پردازش نبود."
NOT_COMPUTABLE = "این آمار در حال حاضر قابل محاسبه نیست."


class CategoryResolver(Protocol):
    def rank(self, phrase: str, top_k: int = 3) -> list[str]: ...


@dataclass(frozen=True)
class AnalyticsAnswer:
    reply: str
    request: AnalyticsRequest | None = None
    result: AnalyticsResult | None = None


class AnalyticsFlow:
    def __init__(
        self,
        analytics: CategoryAnalytics,
        extract: Callable[[str], AnalyticsRequest | None],
        categories: CategoryResolver,
        titles: Mapping[int, str] | None = None,
    ) -> None:
        self._analytics = analytics
        self._extract = extract
        self._categories = categories
        self._titles = titles

    def answer(self, query: str) -> AnalyticsAnswer:
        request = self._extract(query)
        if request is None:
            return AnalyticsAnswer(FAILED)
        if request.kind == "none":
            return AnalyticsAnswer(NOT_COMPUTABLE, request)
        ranked = self._categories.rank(request.category, 1) if request.category else []
        if not ranked:
            if request.category:
                reply = f"دسته «{request.category}» پیدا نشد."
            else:
                reply = MESSAGES["unknown_category"]
            return AnalyticsAnswer(reply, request)
        result = self._analytics.run(request.kind, ranked[0])
        return AnalyticsAnswer(render_analytics(result, self._titles), request, result)
