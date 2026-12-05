"""Filter extraction: turn a shopping question into structured constraints.

The output has a product-type phrase, a cheap flag, and a satisfaction level. The phrase
is mapped to a category by BM25 over category names, so the scorer measures the whole
step. Gold comes from each golden item's intent. Invalid output counts as wrong on every
field. Part of the evaluation of the search pipeline; the rule extractor here is the
baseline any model has to beat.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import duckdb
import typer
from pydantic import BaseModel, ConfigDict

from digikala_assistant.evaluation.candidates import load_stats
from digikala_assistant.evaluation.schema import GoldenItem, load_items
from digikala_assistant.evaluation.search_baseline import select_items
from digikala_assistant.retrieval.bm25 import BM25Index
from digikala_assistant.retrieval.text import normalize, tokenize

app = typer.Typer(add_completion=False)

CHEAP_MARKERS = (
    "ارزان",
    "ارزون",
    "گرون نباشه",
    "گران نباشه",
    "کم هزینه",
    "اقتصادی",
    "به صرفه",
)
STRONG_MARKERS = ("خیلی", "عالی", "بسیار")


class ExtractedFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: str
    cheap: bool
    satisfaction: Literal["normal", "high"]


def gold_filters(item: GoldenItem) -> ExtractedFilters:
    intent = item.structured_intent or {}
    high = (intent.get("min_recommend_rate") or 0.0) >= 0.85
    return ExtractedFilters(
        category=intent["category2"],
        cheap=intent.get("price_band") == "cheap",
        satisfaction="high" if high else "normal",
    )


def rule_extract(query: str) -> ExtractedFilters:
    text = normalize(query)
    tokens = text.split()
    return ExtractedFilters(
        category=query,
        cheap=any(marker in text for marker in CHEAP_MARKERS),
        satisfaction="high" if any(marker in tokens for marker in STRONG_MARKERS) else "normal",
    )


class CategoryIndex:
    """BM25 over category names, to map an extracted product-type phrase to a category."""

    def __init__(self, names: Sequence[str]) -> None:
        self._names = sorted(set(names))
        self._index = BM25Index().fit(
            list(range(len(self._names))), [tokenize(name) for name in self._names]
        )

    def rank(self, phrase: str, top_k: int = 3) -> list[str]:
        return [self._names[i] for i, _ in self._index.search(tokenize(phrase), top_k)]


def score_extraction(
    predictions: Mapping[str, ExtractedFilters | None],
    golds: Mapping[str, ExtractedFilters],
    index: CategoryIndex,
) -> dict[str, float]:
    n = len(golds)
    if n == 0:
        raise ValueError("no gold filters to score")
    counts = dict.fromkeys(("valid", "cheap", "satisfaction", "hit1", "hit3", "all"), 0)
    for item_id, gold in golds.items():
        pred = predictions.get(item_id)
        if pred is None:
            continue
        ranked = index.rank(pred.category, 3)
        cheap_ok = pred.cheap == gold.cheap
        satisfaction_ok = pred.satisfaction == gold.satisfaction
        hit1 = bool(ranked) and ranked[0] == gold.category
        counts["valid"] += 1
        counts["cheap"] += cheap_ok
        counts["satisfaction"] += satisfaction_ok
        counts["hit1"] += hit1
        counts["hit3"] += gold.category in ranked
        counts["all"] += cheap_ok and satisfaction_ok and hit1
    return {
        "n": float(n),
        "valid_rate": counts["valid"] / n,
        "cheap_acc": counts["cheap"] / n,
        "satisfaction_acc": counts["satisfaction"] / n,
        "category_hit@1": counts["hit1"] / n,
        "category_hit@3": counts["hit3"] / n,
        "all_correct": counts["all"] / n,
    }


@app.command()
def main(
    candidates: Path = Path("evals/golden/candidates/search.jsonl"),
    paraphrases: Path = Path("evals/golden/paraphrases.json"),
    products: Path = Path("data/processed/products.parquet"),
    reviews: Path = Path("data/processed/reviews.parquet"),
    index_sample: Path = Path("data/splits/index_sample.parquet"),
    split: str = "dev",
    out_dir: Path = Path("evals/results"),
) -> None:
    items = select_items(load_items(candidates), split)
    rewrites = json.loads(paraphrases.read_text(encoding="utf-8"))
    stats = load_stats(duckdb.connect(), products, reviews, index_sample)
    index = CategoryIndex([entry.category2 for entry in stats])
    golds = {item.id: gold_filters(item) for item in items}
    query_sets = {
        "template": {item.id: item.query for item in items},
        "paraphrase": {item.id: rewrites[item.id][0] for item in items},
    }
    n_categories = len({entry.category2 for entry in stats})
    typer.echo(f"split={split} items={len(items)} category names={n_categories}")
    results: dict[str, dict[str, float]] = {}
    for name, queries in query_sets.items():
        predictions = {item_id: rule_extract(query) for item_id, query in queries.items()}
        metrics = score_extraction(predictions, golds, index)
        results[name] = metrics
        typer.echo(
            f"rule/{name}: "
            + " ".join(f"{key}={value:.3f}" for key, value in metrics.items() if key != "n")
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"extraction_rule_{split}.json"
    payload = {"extractor": "rule", "split": split, "results": results}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    typer.echo(f"wrote {path}")


if __name__ == "__main__":
    app()
