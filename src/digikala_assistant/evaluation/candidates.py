"""Candidate golden items for search and analytics, generated from the cleaned data.

Search items are defined by explicit rules over the tables, so the gold set is computed
exactly and needs no per-item human verification. A random audit sample measures how
noisy the category labels make it. Analytics gold is computed the same way.
Draft queries come from Persian templates and are placeholders for later paraphrasing.

Scope: products in the RAG index sample that have a price and a category.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import typer

from digikala_assistant.evaluation.schema import GoldenItem, Provenance, Task, save_items

app = typer.Typer(add_completion=False)

GENERATOR = "intent_sampler_v2"
MIN_LABELED = 20
CHEAP_MAX_PERCENTILE = 0.3
RATE_LEVELS = (0.7, 0.85)
MAX_PRICE_RATIO = 5.0
PRICED_SHARE = 0.4
SEARCH_MIN_GOLD = 5
SEARCH_MAX_GOLD = 60
LOW_MIN_LABELED = 30
LOW_MAX_RATE = 0.6
LOW_MIN_GOLD = 3
LOW_MAX_GOLD = 50
BRAND_MIN_LABELED = 100
BRAND_MIN_COUNT = 4
BRAND_TOP = 3
SHARE_MIN_LABELED = 200
MISC_BRANDS = {"متفرقه"}

PRICE_PHRASE = {None: "", "cheap": "ارزان"}
RATE_PHRASE = {
    0.7: "که خریدارها ازش راضی باشن",
    0.85: "که خریدارها خیلی ازش راضی باشن",
}
ANALYTICS_QUERIES = {
    "low_recommend_products": (
        "در دسته {category} کدام محصولات نظر زیادی دارند اما درصد پیشنهاد خرید پایینی دارند؟"
    ),
    "top_brands": "کاربران از کدام برندهای دسته {category} بیشتر راضی هستند؟",
    "not_recommended_share": (
        "چند درصد از کاربران در دسته {category} محصول را پیشنهاد نکرده\u200cاند؟"
    ),
}
SEARCH_NOTES = (
    "Gold: every product in the index scope that satisfies the rule. Rule: category2; "
    "optional 'cheap' = price at or below the 30th percentile within the category, used "
    "only where the 90th/10th percentile price ratio is at most 5; at least 20 labeled "
    "reviews and a recommend rate at or above the threshold. Known noise: category "
    "labels can hold off-type products, which the audit sample measures. Draft query "
    "from a template."
)
ANALYTICS_NOTES = (
    "Gold computed from the cleaned tables over products in the index scope. Recommend "
    "rate = recommended / all labeled reviews (recommended, not_recommended, no_idea). "
    "Draft query from a template."
)


@dataclass(frozen=True)
class ProductStats:
    product_id: int
    vertical: str
    category2: str
    brand: str | None
    price: int
    price_pct: float
    n_labeled: int
    n_rec: int
    n_not: int

    @property
    def rec_rate(self) -> float | None:
        return self.n_rec / self.n_labeled if self.n_labeled else None


Groups = dict[tuple[str, str], list[ProductStats]]


def load_stats(
    con: duckdb.DuckDBPyConnection, products: Path, reviews: Path, index_sample: Path
) -> list[ProductStats]:
    rows = con.execute(
        f"""
        WITH scope AS (SELECT DISTINCT product_id FROM read_parquet('{index_sample}')),
        counts AS (
            SELECT product_id,
                   count(*) FILTER (WHERE recommendation IS NOT NULL) AS n_labeled,
                   count(*) FILTER (WHERE recommendation = 'recommended') AS n_rec,
                   count(*) FILTER (WHERE recommendation = 'not_recommended') AS n_not
            FROM read_parquet('{reviews}')
            GROUP BY 1
        )
        SELECT p.product_id, p.vertical, p.category2, p.brand, p.price_rial,
               percent_rank() OVER (
                   PARTITION BY p.vertical, p.category2 ORDER BY p.price_rial
               ) AS price_pct,
               coalesce(c.n_labeled, 0), coalesce(c.n_rec, 0), coalesce(c.n_not, 0)
        FROM read_parquet('{products}') p
        JOIN scope s USING (product_id)
        LEFT JOIN counts c USING (product_id)
        WHERE p.price_rial IS NOT NULL AND p.category2 IS NOT NULL
          AND p.vertical IS NOT NULL
        """
    ).fetchall()
    return sorted((ProductStats(*row) for row in rows), key=lambda stats: stats.product_id)


def group_stats(stats: Sequence[ProductStats]) -> Groups:
    groups: Groups = defaultdict(list)
    for item in stats:
        groups[(item.vertical, item.category2)].append(item)
    return dict(groups)


def price_ratio(members: Sequence[ProductStats]) -> float:
    """90th over 10th percentile price: a cheap measure of how uniform prices are."""
    prices = sorted(member.price for member in members)
    if not prices:
        return float("inf")
    low = prices[int(0.1 * (len(prices) - 1))]
    high = prices[int(0.9 * (len(prices) - 1))]
    return high / low if low > 0 else float("inf")


def in_price_band(price_pct: float, band: str | None) -> bool:
    if band is None:
        return True
    if band == "cheap":
        return price_pct <= CHEAP_MAX_PERCENTILE
    raise ValueError(f"unknown price band: {band!r}")


def search_matches(
    members: Sequence[ProductStats],
    band: str | None,
    min_rate: float,
    min_labeled: int = MIN_LABELED,
) -> list[int]:
    matched = []
    for product in members:
        if not in_price_band(product.price_pct, band):
            continue
        rate = product.rec_rate
        if product.n_labeled < min_labeled or rate is None or rate < min_rate:
            continue
        matched.append(product.product_id)
    return sorted(matched)


def low_recommend_products(members: Sequence[ProductStats]) -> list[int]:
    return sorted(
        product.product_id
        for product in members
        if product.n_labeled >= LOW_MIN_LABELED
        and product.rec_rate is not None
        and product.rec_rate <= LOW_MAX_RATE
    )


def top_brands(members: Sequence[ProductStats]) -> list[dict[str, Any]] | None:
    labeled: dict[str, int] = defaultdict(int)
    recommended: dict[str, int] = defaultdict(int)
    for product in members:
        if product.brand is None or product.brand in MISC_BRANDS:
            continue
        labeled[product.brand] += product.n_labeled
        recommended[product.brand] += product.n_rec
    qualifying = [
        (brand, recommended[brand] / total, total)
        for brand, total in labeled.items()
        if total >= BRAND_MIN_LABELED
    ]
    if len(qualifying) < BRAND_MIN_COUNT:
        return None
    qualifying.sort(key=lambda entry: (-entry[1], -entry[2], entry[0]))
    return [
        {"brand": brand, "recommend_rate": round(rate, 4), "labeled_reviews": total}
        for brand, rate, total in qualifying[:BRAND_TOP]
    ]


def not_recommended_share(members: Sequence[ProductStats]) -> dict[str, Any] | None:
    labeled = sum(product.n_labeled for product in members)
    if labeled < SHARE_MIN_LABELED:
        return None
    not_recommended = sum(product.n_not for product in members)
    return {"value": round(not_recommended / labeled, 4), "labeled_reviews": labeled}


def draft_search_query(category2: str, band: str | None, min_rate: float) -> str:
    parts = [category2, PRICE_PHRASE[band], RATE_PHRASE[min_rate]]
    return " ".join(part for part in parts if part)


def _item_id(prefix: str, payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return f"{prefix}-{hashlib.sha256(raw).hexdigest()[:10]}"


def _provenance() -> Provenance:
    return Provenance(source="template", generator=GENERATOR)


def _pick(
    pool: Sequence[Any],
    rng: random.Random,
    limit: int,
    key: Callable[[Any], str],
    cap: int,
) -> list[Any]:
    shuffled = list(pool)
    rng.shuffle(shuffled)
    counts: dict[str, int] = defaultdict(int)
    picked: list[Any] = []
    for entry in shuffled:
        if len(picked) >= limit:
            break
        if counts[key(entry)] >= cap:
            continue
        counts[key(entry)] += 1
        picked.append(entry)
    return picked


def sample_search_items(
    groups: Groups,
    *,
    seed: int = 42,
    per_vertical: int = 12,
    per_group: int = 2,
    min_group: int = 30,
    min_gold: int = SEARCH_MIN_GOLD,
    max_gold: int = SEARCH_MAX_GOLD,
    max_price_ratio: float = MAX_PRICE_RATIO,
    priced_share: float = PRICED_SHARE,
) -> list[GoldenItem]:
    rng = random.Random(seed)
    priced_pool: dict[str, list[tuple]] = defaultdict(list)
    plain_pool: dict[str, list[tuple]] = defaultdict(list)
    for (vertical, category2), members in sorted(groups.items()):
        if len(members) < min_group:
            continue
        bands: tuple[str | None, ...] = (None,)
        if price_ratio(members) <= max_price_ratio:
            bands = (None, "cheap")
        for band in bands:
            for min_rate in RATE_LEVELS:
                gold = search_matches(members, band, min_rate)
                if min_gold <= len(gold) <= max_gold:
                    pool = priced_pool if band else plain_pool
                    pool[vertical].append((category2, band, min_rate, gold))
    items: list[GoldenItem] = []
    quota = round(per_vertical * priced_share)
    for vertical in sorted(set(priced_pool) | set(plain_pool)):
        priced = _pick(priced_pool.get(vertical, []), rng, quota, lambda e: e[0], per_group)
        plain = _pick(
            plain_pool.get(vertical, []),
            rng,
            per_vertical - len(priced),
            lambda e: e[0],
            per_group,
        )
        for category2, band, min_rate, gold in priced + plain:
            intent = {
                "vertical": vertical,
                "category2": category2,
                "price_band": band,
                "cheap_max_percentile": CHEAP_MAX_PERCENTILE if band else None,
                "min_recommend_rate": min_rate,
                "min_labeled_reviews": MIN_LABELED,
            }
            items.append(
                GoldenItem(
                    id=_item_id("search", intent),
                    task=Task.SEARCH,
                    query=draft_search_query(category2, band, min_rate),
                    relevant_products=gold,
                    structured_intent=intent,
                    reference_notes=SEARCH_NOTES,
                    provenance=_provenance(),
                )
            )
    return items


def sample_analytics_items(
    groups: Groups,
    *,
    seed: int = 42,
    per_family: int = 12,
    per_vertical_cap: int = 2,
    min_group: int = 30,
) -> list[GoldenItem]:
    rng = random.Random(seed)
    low: list[tuple] = []
    brands: list[tuple] = []
    share: list[tuple] = []
    for (vertical, category2), members in sorted(groups.items()):
        if len(members) < min_group:
            continue
        ids = low_recommend_products(members)
        if LOW_MIN_GOLD <= len(ids) <= LOW_MAX_GOLD:
            answer = {
                "product_ids": ids,
                "min_labeled_reviews": LOW_MIN_LABELED,
                "max_recommend_rate": LOW_MAX_RATE,
            }
            low.append((vertical, category2, answer))
        top = top_brands(members)
        if top is not None:
            brands.append((vertical, category2, {"top_brands": top}))
        value = not_recommended_share(members)
        if value is not None:
            share.append((vertical, category2, value))
    items: list[GoldenItem] = []
    families = (
        ("low_recommend_products", low),
        ("top_brands", brands),
        ("not_recommended_share", share),
    )
    for kind, pool in families:
        for vertical, category2, answer in _pick(
            pool, rng, per_family, lambda e: e[0], per_vertical_cap
        ):
            intent = {"kind": kind, "vertical": vertical, "category2": category2}
            items.append(
                GoldenItem(
                    id=_item_id("analytics", intent),
                    task=Task.ANALYTICS,
                    query=ANALYTICS_QUERIES[kind].format(category=category2),
                    relevant_products=answer.get("product_ids", []),
                    structured_intent=intent,
                    reference_answer={"type": kind, **answer},
                    reference_notes=ANALYTICS_NOTES,
                    provenance=_provenance(),
                )
            )
    return items


@app.command()
def main(
    products: Path = Path("data/processed/products.parquet"),
    reviews: Path = Path("data/processed/reviews.parquet"),
    index_sample: Path = Path("data/splits/index_sample.parquet"),
    out_dir: Path = Path("evals/golden/candidates"),
    seed: int = 42,
) -> None:
    con = duckdb.connect()
    groups = group_stats(load_stats(con, products, reviews, index_sample))
    total = sum(len(members) for members in groups.values())
    typer.echo(f"category groups: {len(groups)}, products in scope: {total:,}")
    search = sample_search_items(groups, seed=seed)
    analytics = sample_analytics_items(groups, seed=seed)
    save_items(search, out_dir / "search.jsonl")
    save_items(analytics, out_dir / "analytics.jsonl")
    by_vertical = Counter(item.structured_intent["vertical"] for item in search)
    typer.echo(f"search candidates: {len(search)} {dict(sorted(by_vertical.items()))}")
    priced = sum(1 for item in search if item.structured_intent["price_band"])
    typer.echo(f"search items with a price band: {priced}")
    sizes = sorted(len(item.relevant_products) for item in search)
    if sizes:
        median = sizes[len(sizes) // 2]
        typer.echo(f"search gold size: min={sizes[0]} median={median} max={sizes[-1]}")
    by_kind = Counter(item.reference_answer["type"] for item in analytics)
    typer.echo(f"analytics candidates: {len(analytics)} {dict(sorted(by_kind.items()))}")


if __name__ == "__main__":
    app()
