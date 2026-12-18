"""Export the top search results for blind type-match judging.

For each dev search query the pipeline returns its top results. Annotators see only the
query and the product title and judge whether the product is the kind the shopper asked for.
The category label is withheld, so the judgment does not depend on the labels the pipeline
filters on. Default is the dev split; the test split stays frozen.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import duckdb
import typer

from digikala_assistant.evaluation.candidates import load_stats
from digikala_assistant.evaluation.extraction import CategoryIndex
from digikala_assistant.evaluation.extraction_llm import (
    ExactFirstIndex,
    build_client,
    make_predictor,
)
from digikala_assistant.evaluation.schema import load_items
from digikala_assistant.evaluation.search_baseline import load_product_corpus, select_items
from digikala_assistant.llm.ledger import Ledger
from digikala_assistant.search.product_search import ProductSearcher

app = typer.Typer(add_completion=False)


@app.command()
def main(
    candidates: Path = Path("evals/golden/candidates/search.jsonl"),
    paraphrases: Path = Path("evals/golden/paraphrases.json"),
    products: Path = Path("data/processed/products.parquet"),
    reviews: Path = Path("data/processed/reviews.parquet"),
    index_sample: Path = Path("data/splits/index_sample.parquet"),
    model: str = "gemma4:12b",
    base_url: str = "http://localhost:11434",
    split: str = "dev",
    top_k: int = 3,
    seed: int = 42,
    out_dir: Path = Path("evals/golden/search_type_audit"),
) -> None:
    if split != "dev":
        typer.echo("note: the test split is frozen; use it only for final numbers")
    items = select_items(load_items(candidates), split)
    texts = json.loads(paraphrases.read_text(encoding="utf-8"))
    con = duckdb.connect()
    stats = load_stats(con, products, reviews, index_sample)
    ids, docs = load_product_corpus(con, products, index_sample)
    names = sorted({entry.category2 for entry in stats})
    plain = CategoryIndex(names)
    extract = make_predictor(build_client(model, base_url, Ledger(), "audit"), "choose", plain, 10)
    searcher = ProductSearcher(stats, ids, docs, extract, ExactFirstIndex(names, plain))
    titles = dict(
        con.execute(
            f"""
            SELECT product_id, title FROM read_parquet('{products}')
            WHERE product_id IN (SELECT DISTINCT product_id FROM read_parquet('{index_sample}'))
            """
        ).fetchall()
    )

    rows: list[dict] = []
    status: Counter[str] = Counter()
    for item in items:
        query = texts[item.id][0] if item.id in texts else item.query
        result = searcher.search(query, k=top_k)
        status[result.status] += 1
        for rank, product_id in enumerate(result.product_ids, start=1):
            rows.append(
                {
                    "item": item.id,
                    "query": query,
                    "rank": rank,
                    "product_id": product_id,
                    "title": titles.get(product_id, ""),
                    "category": result.category,
                    "status": result.status,
                }
            )
    random.Random(seed).shuffle(rows)
    labeled = {f"A{number:03d}": row for number, row in enumerate(rows, start=1)}
    lines = [
        f"{label}: query: {row['query']} || product: {row['title']}"
        for label, row in labeled.items()
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "queries_for_judging.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "key.json").write_text(
        json.dumps(labeled, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    typer.echo(f"{len(items)} queries, {len(rows)} results to judge, status {dict(status)}")


if __name__ == "__main__":
    app()
