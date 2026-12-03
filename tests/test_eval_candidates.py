import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from digikala_assistant.evaluation.candidates import (
    group_stats,
    load_stats,
    low_recommend_products,
    not_recommended_share,
    sample_analytics_items,
    sample_search_items,
    search_matches,
    top_brands,
)
from digikala_assistant.evaluation.schema import Task, load_items, save_items


def _fixture(tmp_path):
    """Product i has price i*1000 and 30 labeled reviews; recommend rate depends on brand."""
    rec_counts = [30, 24, 18, 6]
    products = {"product_id": [], "vertical": [], "category2": [], "brand": [], "price_rial": []}
    reviews = {"product_id": [], "recommendation": []}
    for pid in range(1, 42):
        block = min((pid - 1) // 10, 3)
        products["product_id"].append(pid)
        products["vertical"].append("v1")
        products["category2"].append("c1")
        products["brand"].append(f"B{block}")
        products["price_rial"].append(pid * 1000)
        n_rec = rec_counts[block]
        reviews["product_id"] += [pid] * 30
        reviews["recommendation"] += ["recommended"] * n_rec + ["not_recommended"] * (30 - n_rec)
    paths = (
        tmp_path / "products.parquet",
        tmp_path / "reviews.parquet",
        tmp_path / "index.parquet",
    )
    pq.write_table(pa.table(products), paths[0])
    pq.write_table(pa.table(reviews), paths[1])
    pq.write_table(pa.table({"product_id": list(range(1, 41))}), paths[2])
    return paths


def _members(tmp_path):
    groups = group_stats(load_stats(duckdb.connect(), *_fixture(tmp_path)))
    return groups[("v1", "c1")]


def test_load_stats_scopes_and_ranks(tmp_path):
    stats = load_stats(duckdb.connect(), *_fixture(tmp_path))
    by_id = {item.product_id: item for item in stats}
    assert len(stats) == 40
    assert 41 not in by_id
    assert by_id[1].price_pct == 0.0
    assert by_id[40].price_pct == 1.0
    assert by_id[1].n_labeled == 30
    assert by_id[1].rec_rate == 1.0
    assert by_id[40].rec_rate == pytest.approx(0.2)


def test_search_matches_price_and_rate_bands(tmp_path):
    members = _members(tmp_path)
    assert search_matches(members, "cheap", None) == list(range(1, 17))
    assert search_matches(members, "mid", None) == list(range(17, 29))
    assert search_matches(members, None, 0.8) == list(range(1, 21))
    assert search_matches(members, "cheap", 0.9) == list(range(1, 11))
    assert search_matches(members, "mid", 0.8) == list(range(17, 21))
    with pytest.raises(ValueError):
        search_matches(members, "bogus", None)


def test_analytics_answers(tmp_path):
    members = _members(tmp_path)
    assert low_recommend_products(members) == list(range(21, 41))
    top = top_brands(members)
    assert [entry["brand"] for entry in top] == ["B0", "B1", "B2"]
    assert top[0] == {"brand": "B0", "recommend_rate": 1.0, "labeled_reviews": 300}
    assert not_recommended_share(members) == {"value": 0.35, "labeled_reviews": 1200}
    assert top_brands(members[:15]) is None


def test_sample_search_items(tmp_path):
    groups = group_stats(load_stats(duckdb.connect(), *_fixture(tmp_path)))
    options = {"seed": 1, "per_vertical": 3, "per_group": 2, "min_group": 30}
    first = sample_search_items(groups, **options)
    second = sample_search_items(groups, **options)

    assert [item.id for item in first] == [item.id for item in second]
    assert len(first) == 2
    assert len({item.id for item in first}) == 2
    for item in first:
        assert item.task is Task.SEARCH
        assert item.structured_intent["vertical"] == "v1"
        assert 3 <= len(item.relevant_products) <= 100
        assert 41 not in item.relevant_products
        assert item.provenance.source == "template"
        assert item.provenance.verified_by is None

    path = tmp_path / "out.jsonl"
    save_items(first, path)
    assert [item.id for item in load_items(path)] == sorted(item.id for item in first)


def test_sample_analytics_items(tmp_path):
    groups = group_stats(load_stats(duckdb.connect(), *_fixture(tmp_path)))
    items = sample_analytics_items(groups, seed=1, per_family=12, per_vertical_cap=2)

    assert len(items) == 3
    assert all(item.task is Task.ANALYTICS for item in items)
    assert {item.reference_answer["type"] for item in items} == {
        "low_recommend_products",
        "top_brands",
        "not_recommended_share",
    }
