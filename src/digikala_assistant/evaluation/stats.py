"""Per-query scores and bootstrap confidence intervals for retrieval comparisons."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence

from digikala_assistant.evaluation.metrics import (
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def per_query_scores(
    run: Mapping[str, Sequence[int]],
    qrels: Mapping[str, Mapping[int, int]],
    ks: Sequence[int] = (10, 20, 50),
) -> dict[str, dict[str, float]]:
    """Metrics for each query that has at least one relevant item."""
    scores: dict[str, dict[str, float]] = {}
    for query_id, grades in qrels.items():
        relevant = {doc for doc, grade in grades.items() if grade >= 1}
        if not relevant:
            continue
        ranked = run.get(query_id, [])
        row = {"mrr": reciprocal_rank(ranked, relevant)}
        for k in ks:
            row[f"recall@{k}"] = recall_at_k(ranked, relevant, k)
            row[f"precision@{k}"] = precision_at_k(ranked, relevant, k)
            row[f"ndcg@{k}"] = ndcg_at_k(ranked, grades, k)
        scores[query_id] = row
    return scores


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Mean with a percentile bootstrap interval, resampling queries with replacement."""
    if not values:
        raise ValueError("cannot bootstrap an empty sample")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(_mean([values[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot))
    low = means[int(alpha / 2 * n_boot)]
    high = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return _mean(values), low, high


def paired_bootstrap_diff(
    first: Sequence[float],
    second: Sequence[float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Mean of first minus second, with an interval from resampling the paired queries."""
    if len(first) != len(second):
        raise ValueError("paired samples must have the same length")
    differences = [a - b for a, b in zip(first, second, strict=True)]
    return bootstrap_ci(differences, n_boot=n_boot, alpha=alpha, seed=seed)


def summarize(
    scores: Mapping[str, Mapping[str, float]],
    metrics: Sequence[str],
    **kwargs,
) -> dict[str, tuple[float, float, float]]:
    ids = sorted(scores)
    return {
        metric: bootstrap_ci([scores[query_id][metric] for query_id in ids], **kwargs)
        for metric in metrics
    }
