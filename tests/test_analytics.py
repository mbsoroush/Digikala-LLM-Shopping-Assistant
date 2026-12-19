import pytest

from digikala_assistant.analytics.categories import CategoryAnalytics, render_analytics
from digikala_assistant.evaluation.candidates import ProductStats


def _p(pid, brand, labeled, rec, vertical="v1", category="X"):
    return ProductStats(pid, vertical, category, brand, 100, 0.5, labeled, rec, labeled - rec)


BRANDS = [
    _p(1, "A", 60, 54),
    _p(2, "A", 60, 54),
    _p(3, "B", 100, 80),
    _p(4, "C", 100, 70),
    _p(5, "D", 100, 60),
    _p(6, "E", 100, 10),
    _p(7, "متفرقه", 500, 500),
    _p(8, "F", 50, 50),
]


def test_top_brands_ranks_qualifying_brands_and_ignores_misc_and_small_ones():
    result = CategoryAnalytics(BRANDS).run("top_brands", "X")
    top = result.data["top_brands"]
    assert [entry["brand"] for entry in top] == ["A", "B", "C"]
    assert top[0] == {"brand": "A", "recommend_rate": 0.9, "labeled_reviews": 120}
    text = render_analytics(result)
    assert "A: 90% (120 نظر)" in text and "F" not in text


def test_top_brands_without_enough_qualifying_brands_has_no_data():
    result = CategoryAnalytics(BRANDS[:4]).run("top_brands", "X")
    assert result.status == "no_data"


def test_not_recommended_share_and_its_minimum():
    stats = [_p(1, "A", 150, 120), _p(2, "B", 100, 90)]
    result = CategoryAnalytics(stats).run("not_recommended_share", "X")
    assert result.data == {"value": 0.16, "labeled_reviews": 250}
    assert "16.0% از 250" in render_analytics(result)
    small = CategoryAnalytics([_p(1, "A", 100, 90)]).run("not_recommended_share", "X")
    assert small.status == "no_data"


def test_low_recommend_products_need_enough_reviews_and_a_low_rate():
    stats = [_p(1, "A", 40, 20), _p(2, "A", 40, 30), _p(3, "A", 10, 0)]
    result = CategoryAnalytics(stats).run("low_recommend_products", "X")
    assert result.data["product_ids"] == [1]
    assert "1: عنوان" in render_analytics(result, {1: "عنوان"})


def test_category_in_two_verticals_needs_a_choice():
    stats = [_p(1, "A", 40, 20, "v1"), _p(2, "A", 40, 20, "v2")]
    analytics = CategoryAnalytics(stats)
    ambiguous = analytics.run("low_recommend_products", "X")
    assert ambiguous.status == "ambiguous" and ambiguous.verticals == ("v1", "v2")
    assert analytics.run("low_recommend_products", "X", "v2").data["product_ids"] == [2]


def test_unknown_category_and_unknown_kind():
    analytics = CategoryAnalytics(BRANDS)
    assert analytics.run("top_brands", "Z").status == "unknown_category"
    with pytest.raises(ValueError):
        analytics.run("average_rating", "X")


def test_no_data_reply_names_the_category_so_a_wrong_pick_is_visible():
    result = CategoryAnalytics(BRANDS[:4]).run("top_brands", "X")
    assert result.status == "no_data" and "X" in render_analytics(result)
