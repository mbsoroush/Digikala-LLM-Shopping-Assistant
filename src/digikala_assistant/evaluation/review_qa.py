"""Export products and their indexed reviews for relevance annotation.

Each selected product has at most 30 indexed reviews, so an annotator can grade every
review for every question: complete judgments, no pooling bias. Reviews are numbered so
annotation output stays short; a map file restores comment ids.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import duckdb
import typer

from digikala_assistant.retrieval.reviews import review_text

app = typer.Typer(add_completion=False)

MAX_REVIEW_CHARS = 10_000


@dataclass(frozen=True)
class ProductPick:
    product_id: int
    vertical: str
    category2: str | None
    title: str
    n_reviews: int


def round_robin(chosen: Mapping[str, Sequence[ProductPick]]) -> list[ProductPick]:
    """Interleave verticals so every batch mixes product types."""
    order: list[ProductPick] = []
    rounds = max((len(picks) for picks in chosen.values()), default=0)
    for position in range(rounds):
        for vertical in sorted(chosen):
            if position < len(chosen[vertical]):
                order.append(chosen[vertical][position])
    return order


def select_products(
    con: duckdb.DuckDBPyConnection,
    index_sample: Path,
    products: Path,
    *,
    per_vertical: int = 2,
    min_reviews: int = 20,
    seed: int = 42,
) -> list[ProductPick]:
    rows = con.execute(
        f"""
        SELECT s.product_id, s.vertical, p.category2, p.title, count(*) AS n
        FROM read_parquet('{index_sample}') s
        JOIN read_parquet('{products}') p USING (product_id)
        GROUP BY 1, 2, 3, 4
        HAVING count(*) >= {int(min_reviews)}
        ORDER BY 1
        """
    ).fetchall()
    by_vertical: dict[str, list[ProductPick]] = defaultdict(list)
    for product_id, vertical, category2, title, n in rows:
        by_vertical[vertical].append(ProductPick(product_id, vertical, category2, title, n))
    rng = random.Random(seed)
    chosen: dict[str, list[ProductPick]] = {}
    for vertical in sorted(by_vertical):
        pool = by_vertical[vertical]
        rng.shuffle(pool)
        picked: list[ProductPick] = []
        seen: set[str | None] = set()
        for pick in pool:
            if len(picked) < per_vertical and pick.category2 not in seen:
                seen.add(pick.category2)
                picked.append(pick)
        for pick in pool:
            if len(picked) < per_vertical and pick not in picked:
                picked.append(pick)
        chosen[vertical] = picked
    return round_robin(chosen)


def load_reviews(
    con: duckdb.DuckDBPyConnection,
    index_sample: Path,
    product_id: int,
    max_chars: int = MAX_REVIEW_CHARS,
) -> list[tuple[int, str]]:
    rows = con.execute(
        f"""
        SELECT comment_id, title, body, advantages, disadvantages
        FROM read_parquet('{index_sample}')
        WHERE product_id = {int(product_id)}
        ORDER BY comment_id
        """
    ).fetchall()
    reviews = []
    for comment_id, title, body, pros, cons in rows:
        text = " | ".join(review_text(title, body, pros, cons).split("\n"))
        if len(text) > max_chars:
            text = text[: max_chars - 1] + "…"
        reviews.append((comment_id, text))
    return reviews


def format_product_block(
    label: str, pick: ProductPick, reviews: Sequence[tuple[int, str]]
) -> tuple[str, dict[int, int]]:
    lines = [f"### {label} | {pick.vertical} | {pick.category2} | {pick.title}"]
    mapping: dict[int, int] = {}
    for index, (comment_id, text) in enumerate(reviews, start=1):
        lines.append(f"[{index}] {text}")
        mapping[index] = comment_id
    return "\n".join(lines), mapping


@app.command()
def main(
    index_sample: Path = Path("data/splits/index_sample.parquet"),
    products: Path = Path("data/processed/products.parquet"),
    out_dir: Path = Path("scratch/qa_batches"),
    per_vertical: int = 2,
    batch_size: int = 6,
    seed: int = 42,
) -> None:
    con = duckdb.connect()
    picks = select_products(con, index_sample, products, per_vertical=per_vertical, seed=seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(picks), batch_size):
        batch_no = start // batch_size + 1
        blocks: list[str] = []
        mapping: dict[str, dict] = {}
        for offset, pick in enumerate(picks[start : start + batch_size], start=1):
            label = f"B{batch_no}P{offset}"
            reviews = load_reviews(con, index_sample, pick.product_id)
            block, index_map = format_product_block(label, pick, reviews)
            blocks.append(block)
            mapping[label] = {
                "product_id": pick.product_id,
                "reviews": {str(index): cid for index, cid in index_map.items()},
            }
        text = "\n\n".join(blocks) + "\n"
        (out_dir / f"batch_{batch_no:02d}.txt").write_text(text, encoding="utf-8")
        map_path = out_dir / f"batch_{batch_no:02d}_map.json"
        map_path.write_text(json.dumps(mapping, indent=2, ensure_ascii=False), encoding="utf-8")
        typer.echo(f"batch {batch_no}: {len(blocks)} products, {len(text):,} characters")


if __name__ == "__main__":
    app()
