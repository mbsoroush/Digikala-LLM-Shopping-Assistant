"""Product search: constraint extraction, candidate filtering and BM25 ranking.

Extraction gives a category, a price flag and a satisfaction level. The category must
match exactly; price and satisfaction filter the products of that category. If no product
passes, satisfaction and then price are relaxed one at a time and the result lists what
was dropped. The category is never relaxed. Ranking among the matches is BM25 over product
text. It is not evaluated, because the golden set marks every match as relevant.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from digikala_assistant.evaluation.candidates import MIN_LABELED, ProductStats, in_price_band
from digikala_assistant.evaluation.extraction import ExtractedFilters, rule_extract
from digikala_assistant.retrieval.bm25 import BM25Index
from digikala_assistant.retrieval.text import tokenize

RATE_FOR = {"normal": 0.7, "high": 0.85}
Status = Literal["ok", "relaxed", "no_match", "out_of_scope", "extraction_failed"]


class CategoryResolver(Protocol):
    def rank(self, phrase: str, top_k: int = 3) -> list[str]: ...


@dataclass(frozen=True)
class SearchResult:
    status: Status
    filters: ExtractedFilters | None
    category: str | None
    product_ids: tuple[int, ...]
    n_matches: int = 0
    dropped: tuple[str, ...] = ()


class ProductSearcher:
    def __init__(
        self,
        stats: Sequence[ProductStats],
        corpus_ids: Sequence[int],
        corpus_docs: Sequence[str],
        extract: Callable[[str], ExtractedFilters | None],
        categories: CategoryResolver,
    ) -> None:
        self._by_category: dict[str, list[ProductStats]] = defaultdict(list)
        for item in stats:
            self._by_category[item.category2].append(item)
        self._extract = extract
        self._categories = categories
        self._bm25 = BM25Index().fit(list(corpus_ids), [tokenize(doc) for doc in corpus_docs])
        self._size = len(corpus_ids)

    def filters_for(self, query: str) -> ExtractedFilters | None:
        found = self._extract(query)
        if found is None:
            return None
        satisfaction = rule_extract(query).satisfaction
        return ExtractedFilters(
            category=found.category, cheap=found.cheap, satisfaction=satisfaction
        )

    def candidates(self, category: str, cheap: bool, min_rate: float) -> list[ProductStats]:
        band = "cheap" if cheap else None
        kept = []
        for item in self._by_category.get(category, ()):
            rate = item.rec_rate
            if item.n_labeled < MIN_LABELED or not in_price_band(item.price_pct, band):
                continue
            if min_rate and (rate is None or rate < min_rate):
                continue
            kept.append(item)
        return kept

    def _rank(self, query: str, found: Sequence[ProductStats]) -> list[int]:
        scores = dict(self._bm25.search(tokenize(query), self._size))
        ordered = sorted(
            found,
            key=lambda s: (-scores.get(s.product_id, 0.0), -(s.rec_rate or 0.0), s.product_id),
        )
        return [item.product_id for item in ordered]

    def search(self, query: str, k: int | None = 10) -> SearchResult:
        filters = self.filters_for(query)
        if filters is None:
            return SearchResult("extraction_failed", None, None, ())
        ranked = self._categories.rank(filters.category, 1)
        if not ranked:
            return SearchResult("out_of_scope", filters, None, ())
        category = ranked[0]
        attempts: list[tuple[bool, float, tuple[str, ...]]] = [
            (filters.cheap, RATE_FOR[filters.satisfaction], ()),
            (filters.cheap, 0.0, ("satisfaction",)),
        ]
        if filters.cheap:
            attempts.append((False, 0.0, ("satisfaction", "cheap")))
        for cheap, min_rate, dropped in attempts:
            found = self.candidates(category, cheap, min_rate)
            if found:
                ids = self._rank(query, found)
                status: Status = "relaxed" if dropped else "ok"
                shown = ids if k is None else ids[:k]
                return SearchResult(status, filters, category, tuple(shown), len(ids), dropped)
        return SearchResult("no_match", filters, category, ())
