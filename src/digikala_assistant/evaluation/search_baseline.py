"""Lexical retrieval baseline for product search, scored on the golden search items.

Corpus: products in the RAG index sample, one document of title, categories and brand.
Queries: the golden search queries. Gold: the rule-based product sets. Reported on the
dev split by default; the test split stays frozen for final numbers.

Caveat: the template queries contain the category name, which also appears in the
documents, so lexical matching is favoured. Seed and paraphrased queries are the harder
test.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from pathlib import Path

import duckdb
import mlflow
import typer

from digikala_assistant.evaluation.metrics import evaluate_run
from digikala_assistant.evaluation.schema import GoldenItem, assign_split, load_items
from digikala_assistant.retrieval.bm25 import BM25Index
from digikala_assistant.retrieval.text import tokenize

app = typer.Typer(add_completion=False)

KS = (10, 20, 50)
SPLITS = ("dev", "test", "all")


def select_items(items: Sequence[GoldenItem], split: str) -> list[GoldenItem]:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if split == "all":
        return list(items)
    return [item for item in items if assign_split(item.id) == split]


def load_product_corpus(
    con: duckdb.DuckDBPyConnection, products: Path, index_sample: Path
) -> tuple[list[int], list[str]]:
    rows = con.execute(
        f"""
        SELECT p.product_id,
               concat_ws(' ', p.title, p.category1, p.category2, p.brand)
        FROM read_parquet('{products}') p
        JOIN (SELECT DISTINCT product_id FROM read_parquet('{index_sample}')) s
            USING (product_id)
        ORDER BY p.product_id
        """
    ).fetchall()
    return [row[0] for row in rows], [row[1] for row in rows]


def _qrels(items: Sequence[GoldenItem]) -> dict[str, dict[int, int]]:
    return {item.id: {pid: 1 for pid in item.relevant_products} for item in items}


def evaluate_bm25(items, ids, docs, *, k1=1.5, b=0.75, top_k=50, ks=KS) -> dict[str, float]:
    index = BM25Index(k1=k1, b=b).fit(ids, [tokenize(doc) for doc in docs])
    run = {item.id: [pid for pid, _ in index.search(tokenize(item.query), top_k)] for item in items}
    return evaluate_run(run, _qrels(items), ks)


def evaluate_random(items, ids, *, seed=42, top_k=50, ks=KS) -> dict[str, float]:
    rng = random.Random(seed)
    run = {item.id: rng.sample(list(ids), min(top_k, len(ids))) for item in items}
    return evaluate_run(run, _qrels(items), ks)


@app.command()
def main(
    candidates: Path = Path("evals/golden/candidates/search.jsonl"),
    products: Path = Path("data/processed/products.parquet"),
    index_sample: Path = Path("data/splits/index_sample.parquet"),
    split: str = "dev",
    k1: float = 1.5,
    b: float = 0.75,
    top_k: int = 50,
    seed: int = 42,
    out_dir: Path = Path("evals/results"),
    tracking_uri: str = "sqlite:///mlflow.db",
    experiment: str = "retrieval-search-baseline",
) -> None:
    items = select_items(load_items(candidates), split)
    ids, docs = load_product_corpus(duckdb.connect(), products, index_sample)
    typer.echo(f"split={split} queries={len(items)} corpus={len(ids):,} products")

    results = {
        "bm25": evaluate_bm25(items, ids, docs, k1=k1, b=b, top_k=top_k),
        "random": evaluate_random(items, ids, seed=seed, top_k=top_k),
    }
    for name, metrics in results.items():
        keys = [key for key in metrics if key.startswith(("recall", "ndcg", "mrr"))]
        typer.echo(name + ": " + " ".join(f"{key}={metrics[key]:.3f}" for key in keys))

    params = {
        "split": split,
        "k1": k1,
        "b": b,
        "top_k": top_k,
        "seed": seed,
        "n_queries": len(items),
        "corpus_size": len(ids),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"search_baseline_{split}.json"
    payload = {"params": params, "results": results}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    for name, metrics in results.items():
        with mlflow.start_run(run_name=f"{name}_{split}"):
            mlflow.log_params({**params, "retriever": name})
            mlflow.log_metrics({key.replace("@", "_at_"): value for key, value in metrics.items()})
    typer.echo(f"wrote {path}")


if __name__ == "__main__":
    app()
