"""Evaluate an extractor on the hard query set, overall and per difficulty tag.

The hard set holds queries that keyword rules are expected to struggle with: indirect or
negated price, strong satisfaction without marker words, "very" used as an intensifier on
price, synonyms, question forms, noisy context, and out-of-scope requests. For
out-of-scope items the gold category is null and the extractor must abstain.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import duckdb
import typer

from digikala_assistant.evaluation.candidates import load_stats
from digikala_assistant.evaluation.extraction import (
    CategoryIndex,
    ExtractedFilters,
    rule_extract,
)

app = typer.Typer(add_completion=False)

FIELDS = ("category", "cheap", "satisfaction", "all")


def load_hard_set(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def score_hard(
    items: Sequence[dict[str, Any]],
    predict: Callable[[str], ExtractedFilters | None],
    index: CategoryIndex,
) -> dict[str, dict[str, float]]:
    if not items:
        raise ValueError("no hard items to score")
    buckets: dict[str, list[dict[str, bool]]] = defaultdict(list)
    for item in items:
        pred = predict(item["query"])
        if pred is None:
            missing = dict.fromkeys(FIELDS, False)
            buckets["overall"].append(missing)
            for tag in item["tags"]:
                buckets[tag].append(missing)
            continue
        ranked = index.rank(pred.category, 1)
        if item["category"] is None:
            category_ok = not ranked
        else:
            category_ok = bool(ranked) and ranked[0] == item["category"]
        cheap_ok = pred.cheap == item["cheap"]
        satisfaction_ok = pred.satisfaction == item["satisfaction"]
        row = {
            "category": category_ok,
            "cheap": cheap_ok,
            "satisfaction": satisfaction_ok,
            "all": category_ok and cheap_ok and satisfaction_ok,
        }
        buckets["overall"].append(row)
        for tag in item["tags"]:
            buckets[tag].append(row)
    return {
        name: {
            "n": float(len(rows)),
            **{field: sum(row[field] for row in rows) / len(rows) for field in FIELDS},
        }
        for name, rows in buckets.items()
    }


@app.command()
def main(
    hard_set: Path = Path("evals/golden/hard_extraction.json"),
    products: Path = Path("data/processed/products.parquet"),
    reviews: Path = Path("data/processed/reviews.parquet"),
    index_sample: Path = Path("data/splits/index_sample.parquet"),
    out_dir: Path = Path("evals/results"),
) -> None:
    items = load_hard_set(hard_set)
    stats = load_stats(duckdb.connect(), products, reviews, index_sample)
    index = CategoryIndex([entry.category2 for entry in stats])
    results = score_hard(items, rule_extract, index)
    for name in sorted(results, key=lambda key: (key != "overall", key)):
        row = results[name]
        typer.echo(
            f"{name:18} n={int(row['n']):2d} "
            + " ".join(f"{field}={row[field]:.2f}" for field in FIELDS)
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "extraction_rule_hard.json"
    payload = {"extractor": "rule", "results": results}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    typer.echo(f"wrote {path}")


if __name__ == "__main__":
    app()
