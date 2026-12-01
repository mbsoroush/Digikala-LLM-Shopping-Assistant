import math

import pytest

from digikala_assistant.evaluation.metrics import (
    evaluate_run,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_and_precision():
    ranked = [1, 2, 3, 4]
    relevant = {2, 4, 9}
    assert recall_at_k(ranked, relevant, 2) == pytest.approx(1 / 3)
    assert recall_at_k(ranked, relevant, 4) == pytest.approx(2 / 3)
    assert precision_at_k(ranked, relevant, 2) == pytest.approx(1 / 2)
    assert precision_at_k(ranked, relevant, 4) == pytest.approx(2 / 4)


def test_reciprocal_rank():
    assert reciprocal_rank([5, 7, 9], {7}) == pytest.approx(0.5)
    assert reciprocal_rank([5, 7, 9], {1}) == 0.0


def test_ndcg_perfect_and_imperfect():
    grades = {1: 2, 2: 1}
    assert ndcg_at_k([1, 2], grades, 2) == pytest.approx(1.0)
    expected = (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))
    assert ndcg_at_k([2, 1], grades, 2) == pytest.approx(expected)
    assert ndcg_at_k([8, 9], grades, 2) == 0.0


def test_evaluate_run_penalizes_missing_queries():
    qrels = {"q1": {10: 2, 11: 0}, "q2": {20: 1}, "q3": {30: 0}}
    run = {"q1": [10, 11]}
    result = evaluate_run(run, qrels, ks=(5,))
    assert result["n_queries"] == 2
    assert result["n_skipped"] == 1
    assert result["recall@5"] == pytest.approx(0.5)
    assert result["mrr"] == pytest.approx(0.5)


def test_evaluate_run_requires_relevant_queries():
    with pytest.raises(ValueError):
        evaluate_run({}, {"q": {1: 0}})
