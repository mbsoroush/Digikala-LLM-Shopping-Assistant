"""Score review retrieval (BM25 variants) on the golden review-QA set.

Answerable questions are scored with ranking metrics against the merged graded labels.
Unanswerable questions are scored on abstention: a retriever should return nothing when no
review answers the question. Reported on the dev split by default; the test split stays
frozen until the final comparison.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import typer

from digikala_assistant.evaluation.review_qa_import import review_qa_splits
from digikala_assistant.evaluation.schema import GoldenItem, load_items
from digikala_assistant.evaluation.stats import (
    bootstrap_ci,
    paired_bootstrap_diff,
    per_query_scores,
)
from digikala_assistant.retrieval.reviews import FIELDS, ReviewIndex, chunks_from_rows

app = typer.Typer(add_completion=False)

KS = (5, 10)
METRICS = ("mrr", "ndcg@5", "recall@5", "recall@10")


@dataclass(frozen=True)
class Config:
    name: str
    stop_df: float | None
    min_coverage: float


CONFIGS = (
    Config("baseline", None, 0.0),
    Config("coverage_0.3", None, 0.3),
    Config("coverage_0.5", None, 0.5),
    Config("coverage_0.7", None, 0.7),
    Config("stop_df_0.05", 0.05, 0.0),
    Config("stop_df_0.15", 0.15, 0.0),
)


def ranked_comments(
    index: ReviewIndex, product_id: int, query: str, min_coverage: float, top_k: int
) -> list[int]:
    hits = index.search_product(product_id, query, top_k * 3, min_coverage)
    seen: list[int] = []
    for chunk, _ in hits:
        if chunk.comment_id not in seen:
            seen.append(chunk.comment_id)
    return seen[:top_k]


def run_config(
    index: ReviewIndex, items: Sequence[GoldenItem], min_coverage: float, top_k: int
) -> dict[str, list[int]]:
    return {
        item.id: ranked_comments(index, item.product_ids[0], item.query, min_coverage, top_k)
        for item in items
    }


def _rate(flags: Sequence[bool]) -> float:
    return sum(flags) / len(flags) if flags else float("nan")


def score_config(
    run: Mapping[str, Sequence[int]],
    answerable: Sequence[GoldenItem],
    unanswerable: Sequence[GoldenItem],
) -> dict[str, Any]:
    graded = {
        item.id: {judgment.comment_id: judgment.grade for judgment in item.relevant_reviews}
        for item in answerable
    }
    direct = {
        item.id: {j.comment_id: 1 for j in item.relevant_reviews if j.grade == 2}
        for item in answerable
    }
    return {
        "per_query": per_query_scores(run, graded, KS),
        "direct": per_query_scores(run, direct, (5,)),
        "abstain_unanswerable": _rate([not run.get(item.id) for item in unanswerable]),
        "abstain_answerable": _rate([not run.get(item.id) for item in answerable]),
    }


def _format(triple: Sequence[float]) -> str:
    mean, low, high = triple
    return f"{mean:.3f} [{low:.3f},{high:.3f}]"


@app.command()
def main(
    golden: Path = Path("evals/golden/review_qa/golden_review_qa.jsonl"),
    index_sample: Path = Path("data/splits/index_sample.parquet"),
    split: str = "dev",
    top_k: int = 10,
    n_boot: int = 2000,
    seed: int = 42,
    out_dir: Path = Path("evals/results"),
) -> None:
    if split not in ("dev", "test", "all"):
        raise typer.BadParameter("split must be dev, test, or all")
    all_items = load_items(golden)
    splits = review_qa_splits(all_items)
    items = [item for item in all_items if split == "all" or splits[item.id] == split]
    answerable = [item for item in items if item.reference_answer["answerable"]]
    unanswerable = [item for item in items if not item.reference_answer["answerable"]]
    typer.echo(f"split={split} answerable={len(answerable)} unanswerable={len(unanswerable)}")
    if split != "dev":
        typer.echo("note: the test split is frozen; use it only for final numbers")

    rows = (
        duckdb.connect().execute(f"SELECT {FIELDS} FROM read_parquet('{index_sample}')").fetchall()
    )
    chunks = chunks_from_rows(rows)
    indexes = {
        stop: ReviewIndex().fit_chunks(chunks, stop_df=stop)
        for stop in sorted({config.stop_df for config in CONFIGS}, key=lambda v: (v is not None, v))
    }

    options = {"n_boot": n_boot, "seed": seed}
    report: dict[str, Any] = {}
    baseline: dict[str, dict[str, float]] = {}
    for config in CONFIGS:
        run = run_config(indexes[config.stop_df], items, config.min_coverage, top_k)
        result = score_config(run, answerable, unanswerable)
        per_query = result["per_query"]
        ids = sorted(per_query)
        row = {
            metric: list(bootstrap_ci([per_query[q][metric] for q in ids], **options))
            for metric in METRICS
        }
        direct_ids = sorted(result["direct"])
        row["direct_recall@5"] = list(
            bootstrap_ci([result["direct"][q]["recall@5"] for q in direct_ids], **options)
        )
        if config.name == "baseline":
            baseline = per_query
        diff = list(
            paired_bootstrap_diff(
                [per_query[q]["ndcg@5"] for q in ids],
                [baseline[q]["ndcg@5"] for q in ids],
                **options,
            )
        )
        typer.echo(
            f"{config.name:14} n={len(ids)} ndcg@5 {_format(row['ndcg@5'])} "
            f"recall@5 {_format(row['recall@5'])}"
        )
        typer.echo(
            f"{'':14} mrr {_format(row['mrr'])} recall@10 {_format(row['recall@10'])} "
            f"direct_recall@5 {_format(row['direct_recall@5'])}"
        )
        typer.echo(
            f"{'':14} abstain: unanswerable={result['abstain_unanswerable']:.2f} "
            f"answerable={result['abstain_answerable']:.2f}  "
            f"ndcg@5 vs baseline {diff[0]:+.3f} [{diff[1]:+.3f},{diff[2]:+.3f}]"
        )
        report[config.name] = {
            "stop_df": config.stop_df,
            "min_coverage": config.min_coverage,
            "metrics": row,
            "ndcg5_diff_vs_baseline": diff,
            "abstain_unanswerable": result["abstain_unanswerable"],
            "abstain_answerable": result["abstain_answerable"],
            "n_scored": len(ids),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"review_retrieval_{split}.json"
    payload = {
        "split": split,
        "top_k": top_k,
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "configs": report,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    typer.echo(f"wrote {path}")


if __name__ == "__main__":
    app()
