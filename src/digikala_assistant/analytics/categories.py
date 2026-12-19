"""Category analytics: numbers come from the functions that define the golden answers.

The tools compute and never go through a language model, so every figure in a reply can be
checked against the tables. Narration is a fixed Persian template for the same reason.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from digikala_assistant.evaluation.candidates import (
    LOW_MAX_RATE,
    LOW_MIN_LABELED,
    ProductStats,
    group_stats,
    low_recommend_products,
    not_recommended_share,
    top_brands,
)

KINDS = ("top_brands", "low_recommend_products", "not_recommended_share")
Status = Literal["ok", "ambiguous", "no_data", "unknown_category"]
SHOWN_PRODUCTS = 10
MESSAGES = {
    "ambiguous": "این دسته در چند حوزه وجود دارد، یکی را مشخص کنید: ",
    "no_data": "برای این دسته داده کافی وجود ندارد.",
    "unknown_category": "این دسته پیدا نشد.",
}


@dataclass(frozen=True)
class AnalyticsResult:
    kind: str
    status: Status
    category: str
    vertical: str | None = None
    verticals: tuple[str, ...] = ()
    data: Mapping[str, Any] = field(default_factory=dict)


class CategoryAnalytics:
    def __init__(self, stats: Sequence[ProductStats]) -> None:
        self._groups = group_stats(stats)
        self._verticals: dict[str, list[str]] = defaultdict(list)
        for vertical, category in sorted(self._groups):
            self._verticals[category].append(vertical)

    def run(self, kind: str, category: str, vertical: str | None = None) -> AnalyticsResult:
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        options = tuple(self._verticals.get(category, ()))
        if not options:
            return AnalyticsResult(kind, "unknown_category", category)
        if vertical is None and len(options) > 1:
            return AnalyticsResult(kind, "ambiguous", category, verticals=options)
        chosen = vertical or options[0]
        if (chosen, category) not in self._groups:
            return AnalyticsResult(kind, "unknown_category", category)
        members = self._groups[(chosen, category)]
        data: Mapping[str, Any] | None
        if kind == "top_brands":
            brands = top_brands(members)
            data = None if brands is None else {"top_brands": brands}
        elif kind == "not_recommended_share":
            data = not_recommended_share(members)
        else:
            data = {
                "product_ids": low_recommend_products(members),
                "min_labeled_reviews": LOW_MIN_LABELED,
                "max_recommend_rate": LOW_MAX_RATE,
            }
        if data is None:
            return AnalyticsResult(kind, "no_data", category, chosen, options)
        return AnalyticsResult(kind, "ok", category, chosen, options, data)


def _label(product_id: int, titles: Mapping[int, str]) -> str:
    title = titles.get(product_id)
    return f"{product_id}: {title}" if title else str(product_id)


def render_analytics(result: AnalyticsResult, titles: Mapping[int, str] | None = None) -> str:
    if result.status == "ambiguous":
        return MESSAGES["ambiguous"] + "، ".join(result.verticals)
    if result.status == "no_data":
        return f"برای دسته {result.category} داده کافی وجود ندارد."
    if result.status != "ok":
        return MESSAGES[result.status]
    data, name = result.data, result.category
    if result.kind == "top_brands":
        lines = [f"برندهای دسته {name} با بیشترین درصد پیشنهاد خرید:"]
        for entry in data["top_brands"]:
            rate = entry["recommend_rate"] * 100
            lines.append(f"{entry['brand']}: {rate:.0f}% ({entry['labeled_reviews']} نظر)")
        return "\n".join(lines)
    if result.kind == "not_recommended_share":
        return (
            f"{data['value'] * 100:.1f}% از {data['labeled_reviews']} نظر دارای برچسب "
            f"در دسته {name} پیشنهاد نشده‌اند."
        )
    ids = data["product_ids"]
    if not ids:
        return "محصولی با این شرایط پیدا نشد."
    rate = data["max_recommend_rate"] * 100
    lines = [
        f"محصولات دسته {name} با دست‌کم {data['min_labeled_reviews']} نظر دارای برچسب "
        f"و درصد پیشنهاد خرید حداکثر {rate:.0f}%:"
    ]
    names = titles or {}
    lines += [_label(product_id, names) for product_id in ids[:SHOWN_PRODUCTS]]
    if len(ids) > SHOWN_PRODUCTS:
        lines.append(f"و {len(ids) - SHOWN_PRODUCTS} محصول دیگر")
    return "\n".join(lines)
