"""Dense and hybrid review retrieval compared with BM25 on the golden review-QA set.

Only the products of the selected questions need embeddings (at most 30 indexed reviews
each), so the comparison runs locally. BM25 uses the full-corpus index, as in the baseline.
Hybrid is reciprocal rank fusion of the BM25 and dense rankings. Abstention is measured
threshold-free: the AUC of the top retrieval score for separating answerable from
unanswerable questions (BM25 score or cosine similarity); hybrid has no comparable score.
Reported on the dev split by default; the test split stays frozen.
"""

from __future__ import annotations

import gc
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import typer

from digikala_assistant.evaluation.review_qa_import import review_qa_splits
from digikala_assistant.evaluation.review_retrieval import ranked_comments, score_config
from digikala_assistant.evaluation.schema import GoldenItem, load_items
from digikala_assistant.evaluation.stats import bootstrap_ci, paired_bootstrap_diff
from digikala_assistant.retrieval.dense import Embedder, build_embedder
from digikala_assistant.retrieval.reviews import FIELDS, Chunk, build_index, chunks_from_rows

app = typer.Typer(add_completion=False)

METRICS = ("mrr", "ndcg@5", "recall@5", "recall@10")


def auc_score(positives: Sequence[float], negatives: Sequence[float]) -> float:
    """Probability that a positive scores above a negative (ties count half)."""
    if not positives or not negatives:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def rrf(rankings: Sequence[Sequence[int]], k: int = 60) -> list[int]:
    """Reciprocal rank fusion; ties are broken by item id."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for position, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (k + position)
    return [item for item, _ in sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))]


def dense_ranking(
    matrix: np.ndarray, chunks: Sequence[Chunk], vector: np.ndarray, top_k: int
) -> tuple[list[int], float]:
    """Comment ids ranked by their best chunk's cosine similarity, plus the top similarity."""
    if len(chunks) == 0:
        return [], float("-inf")
    similarity = matrix @ vector
    order = np.argsort(-similarity, kind="stable")
    ranked: list[int] = []
    for index in order:
        comment_id = chunks[index].comment_id
        if comment_id not in ranked:
            ranked.append(comment_id)
        if len(ranked) == top_k:
            break
    return ranked, float(similarity[order[0]])


def dense_runs(
    embedder: Embedder,
    items: Sequence[GoldenItem],
    by_product: Mapping[int, Sequence[Chunk]],
    top_k: int,
) -> tuple[dict[str, list[int]], dict[str, float]]:
    matrices = {
        pid: embedder.embed_passages([chunk.text for chunk in chunks])
        for pid, chunks in by_product.items()
        if chunks
    }
    queries = embedder.embed_queries([item.query for item in items])
    run: dict[str, list[int]] = {}
    top: dict[str, float] = {}
    for item, vector in zip(items, queries, strict=True):
        pid = item.product_ids[0]
        if pid not in matrices:
            run[item.id], top[item.id] = [], float("-inf")
        else:
            run[item.id], top[item.id] = dense_ranking(
                matrices[pid], by_product[pid], vector, top_k
            )
    return run, top


def product_chunks(
    con: duckdb.DuckDBPyConnection, index_sample: Path, product_ids: Sequence[int]
) -> dict[int, list[Chunk]]:
    id_list = ", ".join(str(int(pid)) for pid in product_ids)
    rows = con.execute(
        f"SELECT {FIELDS} FROM read_parquet('{index_sample}') WHERE product_id IN ({id_list})"
    ).fetchall()
    by_product: dict[int, list[Chunk]] = defaultdict(list)
    for chunk in sorted(chunks_from_rows(rows), key=lambda c: c.chunk_id):
        by_product[chunk.product_id].append(chunk)
    return dict(by_product)


def run_metrics(
    run: Mapping[str, Sequence[int]],
    answerable: Sequence[GoldenItem],
    unanswerable: Sequence[GoldenItem],
    options: Mapping[str, Any],
) -> tuple[dict[str, dict[str, float]], dict[str, list[float]]]:
    result = score_config(run, answerable, unanswerable)
    per_query = result["per_query"]
    ids = sorted(per_query)
    row = {
        metric: list(bootstrap_ci([per_query[q][metric] for q in ids], **options))
        for metric in METRICS
    }
    direct = [result["direct"][q]["recall@5"] for q in sorted(result["direct"])]
    row["direct_recall@5"] = list(bootstrap_ci(direct, **options))
    return per_query, row


def _fmt(triple: Sequence[float]) -> str:
    return f"{triple[0]:.3f} [{triple[1]:.3f},{triple[2]:.3f}]"


@app.command()
def main(
    golden: Path = Path("evals/golden/review_qa/golden_review_qa.jsonl"),
    index_sample: Path = Path("data/splits/index_sample.parquet"),
    models: str = "bge-m3,e5-large",
    split: str = "dev",
    top_k: int = 10,
    fusion_depth: int = 30,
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

    con = duckdb.connect()
    bm25_index = build_index(con, index_sample)
    by_product = product_chunks(con, index_sample, sorted({i.product_ids[0] for i in items}))
    bm25_deep = {
        item.id: ranked_comments(bm25_index, item.product_ids[0], item.query, 0.0, fusion_depth)
        for item in items
    }
    bm25_top = {}
    for item in items:
        hits = bm25_index.search_product(item.product_ids[0], item.query, 1)
        bm25_top[item.id] = hits[0][1] if hits else 0.0

    runs = {"bm25": {key: value[:top_k] for key, value in bm25_deep.items()}}
    top_scores = {"bm25": bm25_top}
    for name in [part.strip() for part in models.split(",") if part.strip()]:
        try:
            embedder = build_embedder(name)
        except Exception as error:  # a model that cannot load must not stop the others
            typer.echo(f"{name}: skipped ({type(error).__name__}: {error})")
            continue
        dense_run, dense_top = dense_runs(embedder, items, by_product, fusion_depth)
        runs[name] = {key: value[:top_k] for key, value in dense_run.items()}
        runs[f"hybrid_{name}"] = {
            item.id: rrf([bm25_deep[item.id], dense_run[item.id]])[:top_k] for item in items
        }
        top_scores[name] = dense_top
        del embedder
        gc.collect()

    options = {"n_boot": n_boot, "seed": seed}
    report: dict[str, Any] = {}
    baseline: dict[str, dict[str, float]] = {}
    for name, run in runs.items():
        per_query, row = run_metrics(run, answerable, unanswerable, options)
        ids = sorted(per_query)
        if name == "bm25":
            baseline = per_query
        diff = paired_bootstrap_diff(
            [per_query[q]["ndcg@5"] for q in ids], [baseline[q]["ndcg@5"] for q in ids], **options
        )
        auc = None
        if name in top_scores:
            auc = auc_score(
                [top_scores[name][item.id] for item in answerable],
                [top_scores[name][item.id] for item in unanswerable],
            )
        typer.echo(
            f"{name:20} ndcg@5 {_fmt(row['ndcg@5'])} recall@10 {_fmt(row['recall@10'])} "
            f"mrr {_fmt(row['mrr'])}"
        )
        auc_text = "n/a" if auc is None else f"{auc:.2f}"
        typer.echo(
            f"{'':20} direct_recall@5 {_fmt(row['direct_recall@5'])} abstention AUC {auc_text} "
            f"ndcg@5 vs bm25 {diff[0]:+.3f} [{diff[1]:+.3f},{diff[2]:+.3f}]"
        )
        report[name] = {"metrics": row, "ndcg5_diff_vs_bm25": list(diff), "abstention_auc": auc}

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"review_retrieval_dense_{split}.json"
    payload = {
        "split": split,
        "top_k": top_k,
        "fusion_depth": fusion_depth,
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "configs": report,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    typer.echo(f"wrote {path}")


if __name__ == "__main__":
    app()
