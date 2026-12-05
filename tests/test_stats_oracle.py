import pytest

from digikala_assistant.evaluation.candidates import ProductStats
from digikala_assistant.evaluation.metrics import evaluate_run
from digikala_assistant.evaluation.oracle_filter import apply_oracle, passes_intent
from digikala_assistant.evaluation.stats import (
    bootstrap_ci,
    paired_bootstrap_diff,
    per_query_scores,
    summarize,
)

INTENT = {"price_band": "cheap", "min_recommend_rate": 0.85, "min_labeled_reviews": 20}


def _stats(pid, price_pct=0.1, n_labeled=30, n_rec=27):
    return ProductStats(
        product_id=pid,
        vertical="v",
        category2="c",
        brand=None,
        price=1000,
        price_pct=price_pct,
        n_labeled=n_labeled,
        n_rec=n_rec,
        n_not=n_labeled - n_rec,
    )


def test_passes_intent_rules():
    assert passes_intent(_stats(1), INTENT)
    assert not passes_intent(_stats(2, price_pct=0.5), INTENT)
    assert not passes_intent(_stats(3, n_labeled=10, n_rec=10), INTENT)
    assert not passes_intent(_stats(4, n_rec=18), INTENT)
    unpriced = {**INTENT, "price_band": None}
    assert passes_intent(_stats(5, price_pct=0.9), unpriced)


def test_apply_oracle_filters_and_keeps_order():
    stats_by_id = {
        1: _stats(1),
        2: _stats(2, price_pct=0.5),
        3: _stats(3, n_labeled=10, n_rec=10),
        4: _stats(4, n_rec=18),
        5: _stats(5),
    }
    assert apply_oracle([5, 2, 3, 4, 1, 99], INTENT, stats_by_id) == [5, 1]


def test_per_query_scores_match_evaluate_run():
    qrels = {"q1": {10: 1, 11: 1}, "q2": {20: 1}, "q3": {30: 0}}
    run = {"q1": [10, 99, 11], "q2": [5]}
    scores = per_query_scores(run, qrels, ks=(2,))
    aggregate = evaluate_run(run, qrels, ks=(2,))

    assert set(scores) == {"q1", "q2"}
    for metric in ("mrr", "recall@2", "ndcg@2"):
        mean = sum(row[metric] for row in scores.values()) / len(scores)
        assert mean == pytest.approx(aggregate[metric])


def test_bootstrap_ci_is_deterministic_and_brackets_mean():
    values = [0.0, 1.0] * 10
    first = bootstrap_ci(values, n_boot=500, seed=3)
    second = bootstrap_ci(values, n_boot=500, seed=3)
    mean, low, high = first

    assert first == second
    assert mean == pytest.approx(0.5)
    assert low < mean < high


def test_bootstrap_ci_of_constant_values_is_degenerate():
    mean, low, high = bootstrap_ci([0.5] * 10, n_boot=200)
    assert (mean, low, high) == (pytest.approx(0.5), pytest.approx(0.5), pytest.approx(0.5))


def test_paired_bootstrap_diff():
    assert paired_bootstrap_diff([1.0] * 5, [0.0] * 5, n_boot=200) == (1.0, 1.0, 1.0)
    assert paired_bootstrap_diff([0.3] * 4, [0.3] * 4, n_boot=200) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1.0], [1.0, 2.0])


def test_summarize_returns_interval_per_metric():
    scores = {"q1": {"mrr": 1.0, "ndcg@10": 0.5}, "q2": {"mrr": 0.0, "ndcg@10": 0.5}}
    summary = summarize(scores, ["mrr", "ndcg@10"], n_boot=200)

    assert set(summary) == {"mrr", "ndcg@10"}
    assert summary["mrr"][0] == pytest.approx(0.5)
    assert summary["ndcg@10"] == (pytest.approx(0.5), pytest.approx(0.5), pytest.approx(0.5))


def test_bootstrap_rejects_empty_samples():
    with pytest.raises(ValueError):
        bootstrap_ci([])
