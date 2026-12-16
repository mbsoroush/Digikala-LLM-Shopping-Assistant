"""End-to-end product search on the golden search items, next to BM25 and the oracle.

Gold is rule-defined: every product that satisfies the intent is relevant. A search that
applies the right filters therefore returns exactly the gold set, so the score mostly
measures whether the extracted filters are right. It cannot judge the ranking inside the
matches. Default is the dev split with informal paraphrases; the test split stays frozen.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import duckdb
import typer

from digikala_assistant.evaluation.candidates import load_stats
from digikala_assistant.evaluation.extraction import CategoryIndex, gold_filters
from digikala_assistant.evaluation.extraction_llm import (
    ExactFirstIndex,
    build_client,
    make_predictor,
)
from digikala_assistant.evaluation.oracle_filter import apply_oracle
from digikala_assistant.evaluation.schema import load_items
from digikala_assistant.evaluation.search_baseline import load_product_corpus, select_items
from digikala_assistant.evaluation.stats import bootstrap_ci, paired_bootstrap_diff
from digikala_assistant.llm.ledger import Ledger
from digikala_assistant.retrieval.bm25 import BM25Index
from digikala_assistant.retrieval.text import tokenize
from digikala_assistant.search.product_search import ProductSearcher

app = typer.Typer(add_completion=False)


def r_precision(ranked: Sequence[int], gold: set[int]) -> float:
    return sum(pid in gold for pid in list(ranked)[: len(gold)]) / len(gold)


def set_scores(returned: Sequence[int], gold: set[int]) -> tuple[float, float, float]:
    hit = len(set(returned) & gold)
    precision = hit / len(returned) if returned else 0.0
    return precision, hit / len(gold), float(set(returned) == gold)


@app.command()
def main(
    candidates: Path = Path("evals/golden/candidates/search.jsonl"),
    paraphrases: Path = Path("evals/golden/paraphrases.json"),
    products: Path = Path("data/processed/products.parquet"),
    reviews: Path = Path("data/processed/reviews.parquet"),
    index_sample: Path = Path("data/splits/index_sample.parquet"),
    model: str = "gemma4:12b",
    queries: str = "paraphrase",
    split: str = "dev",
    base_url: str = "http://localhost:11434",
    n_boot: int = 2000,
    seed: int = 42,
    limit: int = 0,
    out_dir: Path = Path("evals/results"),
) -> None:
    if queries not in ("paraphrase", "draft"):
        raise typer.BadParameter("queries must be paraphrase or draft")
    if split != "dev":
        typer.echo("note: the test split is frozen; use it only for final numbers")
    items = select_items(load_items(candidates), split)
    if limit:
        items = items[:limit]
    texts = json.loads(paraphrases.read_text(encoding="utf-8"))
    con = duckdb.connect()
    stats = load_stats(con, products, reviews, index_sample)
    stats_by_id = {s.product_id: s for s in stats}
    ids, docs = load_product_corpus(con, products, index_sample)
    names = sorted({s.category2 for s in stats})
    plain = CategoryIndex(names)
    categories = ExactFirstIndex(names, plain)
    client = build_client(model, base_url, Ledger(), "product_search")
    extract = make_predictor(client, "choose", plain, 10)
    searcher = ProductSearcher(stats, ids, docs, extract, categories)
    bm25 = BM25Index().fit(ids, [tokenize(doc) for doc in docs])

    per: dict[str, list[float]] = {
        name: []
        for name in (
            "bm25_rprec",
            "oracle_rprec",
            "pipeline_rprec",
            "pipeline_precision",
            "pipeline_recall",
            "pipeline_exact",
        )
    }
    status: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    for item in items:
        use_paraphrase = queries == "paraphrase" and item.id in texts
        query = texts[item.id][0] if use_paraphrase else item.query
        gold = set(item.relevant_products)
        deep = [pid for pid, _ in bm25.search(tokenize(query), 200)]
        oracle = apply_oracle(deep, item.structured_intent, stats_by_id)
        result = searcher.search(query, k=None)
        status[result.status] += 1
        precision, recall, exact = set_scores(result.product_ids, gold)
        per["bm25_rprec"].append(r_precision(deep, gold))
        per["oracle_rprec"].append(r_precision(oracle, gold))
        per["pipeline_rprec"].append(r_precision(result.product_ids, gold))
        per["pipeline_precision"].append(precision)
        per["pipeline_recall"].append(recall)
        per["pipeline_exact"].append(exact)
        if result.filters is not None:
            want = gold_filters(item)
            ranked = categories.rank(result.filters.category, 1)
            correct["category"] += int(bool(ranked) and ranked[0] == want.category)
            correct["cheap"] += int(result.filters.cheap == want.cheap)
            correct["satisfaction"] += int(result.filters.satisfaction == want.satisfaction)

    options = {"n_boot": n_boot, "seed": seed}
    summary = {name: list(bootstrap_ci(values, **options)) for name, values in per.items()}
    diff = list(paired_bootstrap_diff(per["pipeline_rprec"], per["bm25_rprec"], **options))
    typer.echo(f"split={split} queries={queries} model={model} n={len(items)}")
    for name, (mean, low, high) in summary.items():
        typer.echo(f"{name:20} {mean:.3f} [{low:.3f}, {high:.3f}]")
    typer.echo(f"pipeline - bm25 (R-precision): {diff[0]:+.3f} [{diff[1]:+.3f}, {diff[2]:+.3f}]")
    typer.echo(f"status: {dict(status)}")
    typer.echo(f"extracted filters correct (of {len(items)}): {dict(correct)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"product_search_{split}_{queries}.json"
    payload = {
        "params": {"split": split, "queries": queries, "model": model, "n": len(items)},
        "summary": summary,
        "pipeline_minus_bm25": diff,
        "status": dict(status),
        "filters_correct": dict(correct),
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    typer.echo(f"wrote {path}")


if __name__ == "__main__":
    app()
