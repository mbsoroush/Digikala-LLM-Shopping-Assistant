"""Oracle-filter experiment: BM25 candidates plus the true structured filters.

BM25 retrieves a deep candidate list. The oracle then applies the price band and the
satisfaction rule taken from each item's intent, but not the category, so BM25 still
has to find the category. The gap to plain BM25 is what a filter-extraction step has to
close. The metric intervals come from a bootstrap over queries.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import duckdb
import typer

from digikala_assistant.evaluation.candidates import ProductStats, in_price_band, load_stats
from digikala_assistant.evaluation.schema import load_items
from digikala_assistant.evaluation.search_baseline import load_product_corpus, select_items
from digikala_assistant.evaluation.stats import (
    bootstrap_ci,
    paired_bootstrap_diff,
    per_query_scores,
)
from digikala_assistant.retrieval.bm25 import BM25Index
from digikala_assistant.retrieval.text import tokenize

app = typer.Typer(add_completion=False)

METRICS = ("mrr", "ndcg@10", "recall@10", "recall@20", "recall@50")


def passes_intent(stats: ProductStats, intent: Mapping[str, Any]) -> bool:
    min_labeled = intent.get("min_labeled_reviews") or 0
    min_rate = intent.get("min_recommend_rate") or 0.0
    if stats.n_labeled < min_labeled:
        return False
    rate = stats.rec_rate
    if min_rate and (rate is None or rate < min_rate):
        return False
    return in_price_band(stats.price_pct, intent.get("price_band"))


def apply_oracle(
    candidates: Sequence[int],
    intent: Mapping[str, Any],
    stats_by_id: Mapping[int, ProductStats],
) -> list[int]:
    return [
        pid for pid in candidates if pid in stats_by_id and passes_intent(stats_by_id[pid], intent)
    ]


@app.command()
def main(
    candidates: Path = Path("evals/golden/candidates/search.jsonl"),
    products: Path = Path("data/processed/products.parquet"),
    reviews: Path = Path("data/processed/reviews.parquet"),
    index_sample: Path = Path("data/splits/index_sample.parquet"),
    split: str = "dev",
    depth: int = 200,
    n_boot: int = 2000,
    seed: int = 42,
    out_dir: Path = Path("evals/results"),
) -> None:
    items = select_items(load_items(candidates), split)
    con = duckdb.connect()
    ids, docs = load_product_corpus(con, products, index_sample)
    stats_by_id = {s.product_id: s for s in load_stats(con, products, reviews, index_sample)}
    index = BM25Index().fit(ids, [tokenize(doc) for doc in docs])

    bm25_run: dict[str, list[int]] = {}
    oracle_run: dict[str, list[int]] = {}
    for item in items:
        ranked = [pid for pid, _ in index.search(tokenize(item.query), depth)]
        bm25_run[item.id] = ranked
        oracle_run[item.id] = apply_oracle(ranked, item.structured_intent, stats_by_id)

    qrels = {item.id: {pid: 1 for pid in item.relevant_products} for item in items}
    plain = per_query_scores(bm25_run, qrels)
    oracle = per_query_scores(oracle_run, qrels)
    query_ids = sorted(plain)
    kept = [len(oracle_run[item.id]) for item in items]
    typer.echo(f"split={split} queries={len(query_ids)} depth={depth}")
    typer.echo(f"mean candidates kept by the oracle filter: {sum(kept) / len(kept):.1f}")

    options = {"n_boot": n_boot, "seed": seed}
    results: dict[str, dict[str, list[float]]] = {}
    for metric in METRICS:
        a = [plain[q][metric] for q in query_ids]
        b = [oracle[q][metric] for q in query_ids]
        row = {
            "bm25": list(bootstrap_ci(a, **options)),
            "oracle": list(bootstrap_ci(b, **options)),
            "diff": list(paired_bootstrap_diff(b, a, **options)),
        }
        results[metric] = row
        typer.echo(
            f"{metric:10} bm25 {row['bm25'][0]:.3f} [{row['bm25'][1]:.3f},{row['bm25'][2]:.3f}]"
            f"  oracle {row['oracle'][0]:.3f} [{row['oracle'][1]:.3f},{row['oracle'][2]:.3f}]"
            f"  diff {row['diff'][0]:+.3f} [{row['diff'][1]:+.3f},{row['diff'][2]:+.3f}]"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"oracle_filter_{split}.json"
    payload = {
        "params": {"split": split, "depth": depth, "n_boot": n_boot, "seed": seed},
        "n_queries": len(query_ids),
        "results": results,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    typer.echo(f"wrote {path}")


if __name__ == "__main__":
    app()
