"""View helpers for the demo page: the evidence behind a reply and per-reply usage."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from digikala_assistant.analytics.flow import AnalyticsAnswer
from digikala_assistant.generation.compare import Comparison
from digikala_assistant.generation.grounded import Generation, cited_comment_ids
from digikala_assistant.graph.agent import SIDE_LABELS
from digikala_assistant.search.product_search import SearchResult

USAGE_KEYS = ("requests", "input_tokens", "output_tokens")


@dataclass(frozen=True)
class Evidence:
    label: str
    claim: str
    reviews: tuple[tuple[int, str], ...]


def usage_total(summary: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    return {key: sum(int(row.get(key, 0)) for row in summary.values()) for key in USAGE_KEYS}


def usage_delta(before: Mapping[str, int], after: Mapping[str, int]) -> dict[str, int]:
    return {key: after[key] - before[key] for key in USAGE_KEYS}


def _generations(detail: Any) -> list[tuple[str, Generation]]:
    if isinstance(detail, Generation):
        return [("", detail)]
    if isinstance(detail, Comparison):
        return [
            (label, side.generation) for label, side in zip(SIDE_LABELS, detail.sides, strict=True)
        ]
    return []


def detail_comment_ids(detail: Any) -> list[int]:
    ids: list[int] = []
    for _, generation in _generations(detail):
        if generation.answer is not None:
            ids += cited_comment_ids(generation)
    return sorted(set(ids))


def evidence(detail: Any, texts: Mapping[int, str]) -> list[Evidence]:
    found = []
    for label, generation in _generations(detail):
        answer = generation.answer
        if answer is None or answer.abstain:
            continue
        for claim in answer.claims:
            ids = [
                generation.context_ids[number - 1]
                for number in claim.review_ids
                if 1 <= number <= len(generation.context_ids)
            ]
            reviews = tuple((cid, texts.get(cid, "")) for cid in ids)
            found.append(Evidence(label, claim.text, reviews))
    return found


def describe(detail: Any) -> list[str]:
    if isinstance(detail, SearchResult):
        lines = [f"status: {detail.status}"]
        if detail.category:
            lines.append(f"category: {detail.category}")
        if detail.filters is not None:
            lines.append(
                f"cheap: {detail.filters.cheap}, satisfaction: {detail.filters.satisfaction}"
            )
        if detail.dropped:
            lines.append("dropped: " + ", ".join(detail.dropped))
        return lines
    if isinstance(detail, AnalyticsAnswer) and detail.request is not None:
        return [f"kind: {detail.request.kind}", f"category: {detail.request.category}"]
    return []
