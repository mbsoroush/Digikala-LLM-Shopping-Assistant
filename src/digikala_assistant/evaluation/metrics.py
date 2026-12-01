"""Retrieval metrics: recall@k, precision@k, MRR, and nDCG@k with graded relevance.

A document counts as relevant when its grade is at least 1. Queries missing from a
run are scored as empty rankings, so a system cannot gain by skipping hard queries.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence


def _dedupe(ranked: Sequence[int]) -> list[int]:
    return list(dict.fromkeys(ranked))


def recall_at_k(ranked: Sequence[int], relevant: Collection[int], k: int) -> float:
    relevant_set = set(relevant)
    if not relevant_set:
        raise ValueError("recall is undefined without relevant items")
    return len(set(_dedupe(ranked)[:k]) & relevant_set) / len(relevant_set)


def precision_at_k(ranked: Sequence[int], relevant: Collection[int], k: int) -> float:
    return len(set(_dedupe(ranked)[:k]) & set(relevant)) / k


def reciprocal_rank(ranked: Sequence[int], relevant: Collection[int]) -> float:
    relevant_set = set(relevant)
    for position, item in enumerate(_dedupe(ranked), start=1):
        if item in relevant_set:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranked: Sequence[int], grades: Mapping[int, int], k: int) -> float:
    def gain(grade: int) -> float:
        return 2.0**grade - 1.0

    dcg = sum(
        gain(grades.get(item, 0)) / math.log2(position + 1)
        for position, item in enumerate(_dedupe(ranked)[:k], start=1)
    )
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = sum(
        gain(grade) / math.log2(position + 1) for position, grade in enumerate(ideal, start=1)
    )
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_run(
    run: Mapping[str, Sequence[int]],
    qrels: Mapping[str, Mapping[int, int]],
    ks: Sequence[int] = (5, 10, 20),
) -> dict[str, float]:
    """Mean metrics over queries that have at least one relevant item."""
    totals: dict[str, float] = {}
    evaluated = 0
    skipped = 0
    for query_id, grades in qrels.items():
        relevant = {doc for doc, grade in grades.items() if grade >= 1}
        if not relevant:
            skipped += 1
            continue
        ranked = run.get(query_id, [])
        evaluated += 1
        scores = {"mrr": reciprocal_rank(ranked, relevant)}
        for k in ks:
            scores[f"recall@{k}"] = recall_at_k(ranked, relevant, k)
            scores[f"precision@{k}"] = precision_at_k(ranked, relevant, k)
            scores[f"ndcg@{k}"] = ndcg_at_k(ranked, grades, k)
        for name, value in scores.items():
            totals[name] = totals.get(name, 0.0) + value
    if evaluated == 0:
        raise ValueError("no query has a relevant item")
    result = {name: total / evaluated for name, total in totals.items()}
    result["n_queries"] = float(evaluated)
    result["n_skipped"] = float(skipped)
    return result
