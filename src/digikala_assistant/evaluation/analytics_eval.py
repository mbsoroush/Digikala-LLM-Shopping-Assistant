"""Analytics extraction and end-to-end answers on the golden analytics items.

The tools compute the numbers with the functions that define the gold, so the arithmetic is
not what is tested. Scored per item: the right kind, the right category, and the strict
end to end check that the tool output equals the gold answer exactly. A category that
exists in several verticals counts as answered after the vertical is supplied, and the
number of such prompts is reported. Default is the dev split; the test split stays frozen.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import duckdb
import typer

from digikala_assistant.analytics.categories import CategoryAnalytics
from digikala_assistant.analytics.extract import (
    EXAMPLES,
    AnalyticsRequest,
    build_analytics_client,
    make_extractor,
)
from digikala_assistant.evaluation.candidates import load_stats
from digikala_assistant.evaluation.extraction import CategoryIndex
from digikala_assistant.evaluation.extraction_llm import ExactFirstIndex
from digikala_assistant.evaluation.schema import GoldenItem, load_items
from digikala_assistant.evaluation.search_baseline import select_items
from digikala_assistant.evaluation.stats import bootstrap_ci
from digikala_assistant.llm.ledger import Ledger

app = typer.Typer(add_completion=False)

FIELDS = ("kind", "category", "e2e")


def rule_extract(query: str, rank) -> AnalyticsRequest:
    if "برند" in query:
        kind = "top_brands"
    elif "محصول" in query:
        kind = "low_recommend_products"
    elif "درصد" in query:
        kind = "not_recommended_share"
    else:
        kind = "none"
    ranked = rank(query, 1)
    return AnalyticsRequest(kind=kind, category=ranked[0] if ranked else "")


def score_item(
    item: GoldenItem,
    prediction: AnalyticsRequest | None,
    scoring: ExactFirstIndex,
    analytics: CategoryAnalytics,
) -> dict[str, bool]:
    row = {"kind": False, "category": False, "e2e": False, "asked_vertical": False}
    if prediction is None:
        return row
    intent: dict[str, Any] = item.structured_intent
    row["kind"] = prediction.kind == intent["kind"]
    ranked = scoring.rank(prediction.category, 1) if prediction.category else []
    row["category"] = bool(ranked) and ranked[0] == intent["category2"]
    if row["kind"] and row["category"]:
        result = analytics.run(prediction.kind, ranked[0])
        if result.status == "ambiguous":
            row["asked_vertical"] = True
            result = analytics.run(prediction.kind, ranked[0], intent["vertical"])
        gold = {key: value for key, value in item.reference_answer.items() if key != "type"}
        row["e2e"] = result.status == "ok" and dict(result.data) == gold
    return row


@app.command()
def main(
    candidates: Path = Path("evals/golden/candidates/analytics.jsonl"),
    paraphrases: Path = Path("evals/golden/analytics_paraphrases.json"),
    products: Path = Path("data/processed/products.parquet"),
    reviews: Path = Path("data/processed/reviews.parquet"),
    index_sample: Path = Path("data/splits/index_sample.parquet"),
    model: str = "gemma4:12b",
    queries: str = "paraphrase",
    split: str = "dev",
    base_url: str = "http://localhost:11434",
    n_boot: int = 2000,
    seed: int = 42,
    out_dir: Path = Path("evals/results"),
) -> None:
    if queries not in ("paraphrase", "draft"):
        raise typer.BadParameter("queries must be paraphrase or draft")
    if split != "dev":
        typer.echo("note: the test split is frozen; use it only for final numbers")
    every = load_items(candidates)
    texts = json.loads(paraphrases.read_text(encoding="utf-8"))
    known = {item.query for item in every} | {values[0] for values in texts.values()}
    assert not ({example[1] for example in EXAMPLES} & known), "a few-shot example is gold"
    items = select_items(every, split)
    stats = load_stats(duckdb.connect(), products, reviews, index_sample)
    names = sorted({entry.category2 for entry in stats})
    plain = CategoryIndex(names)
    scoring = ExactFirstIndex(names, plain)
    analytics = CategoryAnalytics(stats)
    ledger = Ledger()
    client = build_analytics_client(model, base_url, ledger)
    systems = {
        "llm": make_extractor(client, plain.rank, 10),
        "rule": lambda query: rule_extract(query, plain.rank),
    }
    typer.echo(f"split={split} queries={queries} model={model} n={len(items)}")
    summary: dict[str, Any] = {}
    options = {"n_boot": n_boot, "seed": seed}
    for name, predict in systems.items():
        rows, misses = [], []
        for item in items:
            use = queries == "paraphrase" and item.id in texts
            query = texts[item.id][0] if use else item.query
            prediction = predict(query)
            row = score_item(item, prediction, scoring, analytics)
            rows.append(row)
            if not row["e2e"]:
                guess = (prediction.kind, prediction.category) if prediction else None
                misses.append((item.structured_intent["kind"], guess, query[:60]))
        summary[name] = {
            field: list(bootstrap_ci([float(r[field]) for r in rows], **options))
            for field in FIELDS
        }
        asked = sum(row["asked_vertical"] for row in rows)
        parts = [f"{f} {summary[name][f][0]:.3f}" for f in FIELDS]
        typer.echo(f"{name:5} {', '.join(parts)}, vertical asked {asked}")
        if name == "llm":
            low, high = summary[name]["e2e"][1:]
            typer.echo(f"  end to end interval [{low:.3f}, {high:.3f}]")
            per_kind: dict[str, list[float]] = defaultdict(list)
            for item, row in zip(items, rows, strict=True):
                per_kind[item.structured_intent["kind"]].append(float(row["e2e"]))
            for kind, values in sorted(per_kind.items()):
                typer.echo(f"  {kind}: {sum(values):.0f}/{len(values)} end to end")
            for gold_kind, guess, query in misses:
                typer.echo(f"  miss gold={gold_kind} pred={guess} | {query}")
    recall = [
        float(item.structured_intent["category2"] in plain.rank(texts[item.id][0], 10))
        for item in items
        if item.id in texts
    ]
    typer.echo(f"BM25 top-10 candidate recall: {sum(recall) / len(recall):.2f}")
    typer.echo(f"requests {ledger.summary().get('analytics', {}).get('requests')}")

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"analytics_{split}_{queries}.json"
    payload = {
        "params": {"split": split, "queries": queries, "model": model, "n": len(items)},
        "summary": summary,
        "candidate_recall": sum(recall) / len(recall),
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    typer.echo(f"wrote {path}")


if __name__ == "__main__":
    app()
