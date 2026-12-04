import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from digikala_assistant.evaluation.candidates import (
    group_stats,
    load_stats,
    low_recommend_products,
    not_recommended_share,
    price_ratio,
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


def _groups(tmp_path):
    return group_stats(load_stats(duckdb.connect(), *_fixture(tmp_path)))


def _members(tmp_path):
    return _groups(tmp_path)[("v1", "c1")]


def test_load_stats_scopes_and_ranks(tmp_path):
    stats = load_stats(duckdb.connect(), *_fixture(tmp_path))
    by_id = {item.product_id: item for item in stats}
    assert len(stats) == 40
    assert 41 not in by_id
    assert by_id[1].price == 1000
    assert by_id[1].price_pct == 0.0
    assert by_id[40].price_pct == 1.0
    assert by_id[1].n_labeled == 30
    assert by_id[1].rec_rate == 1.0
    assert by_id[40].rec_rate == pytest.approx(0.2)


def test_search_matches_rules(tmp_path):
    members = _members(tmp_path)
    assert search_matches(members, None, 0.7) == list(range(1, 21))
    assert search_matches(members, None, 0.85) == list(range(1, 11))
    assert search_matches(members, "cheap", 0.7) == list(range(1, 13))
    assert search_matches(members, "cheap", 0.85) == list(range(1, 11))
    assert search_matches(members, None, 0.7, min_labeled=31) == []
    with pytest.raises(ValueError):
        search_matches(members, "mid", 0.7)


def test_price_ratio(tmp_path):
    assert price_ratio(_members(tmp_path)) == pytest.approx(9.0)
    assert price_ratio([]) == float("inf")


def test_analytics_answers(tmp_path):
    members = _members(tmp_path)
    assert low_recommend_products(members) == list(range(21, 41))
    top = top_brands(members)
    assert [entry["brand"] for entry in top] == ["B0", "B1", "B2"]
    assert top[0] == {"brand": "B0", "recommend_rate": 1.0, "labeled_reviews": 300}
    assert not_recommended_share(members) == {"value": 0.35, "labeled_reviews": 1200}
    assert top_brands(members[:15]) is None


def test_sample_search_items(tmp_path):
    groups = _groups(tmp_path)
    options = {"seed": 1, "per_vertical": 10, "per_group": 10, "min_group": 30}
    with_price = sample_search_items(groups, max_price_ratio=100, **options)
    again = sample_search_items(groups, max_price_ratio=100, **options)
    without_price = sample_search_items(groups, max_price_ratio=2, **options)

    assert [item.id for item in with_price] == [item.id for item in again]
    assert len(with_price) == 4
    assert len({item.id for item in with_price}) == 4
    assert len(without_price) == 2
    assert all(item.structured_intent["price_band"] is None for item in without_price)
    for item in with_price:
        assert item.task is Task.SEARCH
        assert 5 <= len(item.relevant_products) <= 60
        assert 41 not in item.relevant_products
        assert item.structured_intent["vertical"] == "v1"
        assert item.structured_intent["min_recommend_rate"] in (0.7, 0.85)
        assert item.provenance.source == "template"
        assert item.provenance.verified_by is None
        assert "راضی" in item.query
        assert ("ارزان" in item.query) == (item.structured_intent["price_band"] == "cheap")

    path = tmp_path / "out.jsonl"
    save_items(with_price, path)
    assert [item.id for item in load_items(path)] == sorted(item.id for item in with_price)


def test_sample_search_gold_size_bounds(tmp_path):
    groups = _groups(tmp_path)
    options = {"seed": 1, "per_vertical": 10, "per_group": 10, "min_group": 30}

    large = sample_search_items(groups, max_price_ratio=100, min_gold=15, **options)
    assert len(large) == 1
    assert len(large[0].relevant_products) == 20

    small = sample_search_items(groups, max_price_ratio=100, max_gold=11, **options)
    assert len(small) == 2
    assert all(len(item.relevant_products) == 10 for item in small)


def test_sample_analytics_items(tmp_path):
    items = sample_analytics_items(_groups(tmp_path), seed=1, per_family=12, per_vertical_cap=2)

    assert len(items) == 3
    assert all(item.task is Task.ANALYTICS for item in items)
    assert {item.reference_answer["type"] for item in items} == {
        "low_recommend_products",
        "top_brands",
        "not_recommended_share",
    }


def test_priced_items_get_a_guaranteed_share():
    from digikala_assistant.evaluation.candidates import ProductStats

    groups = {}
    for category in range(6):
        members = []
        for index in range(40):
            members.append(
                ProductStats(
                    product_id=category * 100 + index,
                    vertical="v",
                    category2=f"c{category}",
                    brand=None,
                    price=1000 + index * 100,
                    price_pct=index / 39,
                    n_labeled=30,
                    n_rec=30,
                    n_not=0,
                )
            )
        groups[("v", f"c{category}")] = members

    items = sample_search_items(groups, seed=1, per_vertical=10, per_group=2, priced_share=0.8)

    priced = [item for item in items if item.structured_intent["price_band"]]
    assert len(items) == 10
    assert len(priced) == 8
