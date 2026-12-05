import pytest

from digikala_assistant.evaluation.extraction import (
    CategoryIndex,
    ExtractedFilters,
    gold_filters,
    rule_extract,
    score_extraction,
)
from digikala_assistant.evaluation.schema import GoldenItem, Provenance, Task

NAMES = ["کیف و کوله سفری", "پوشک کودک و نوزاد", "لاک ناخن"]


def _item(band, rate, category="لاک ناخن"):
    return GoldenItem(
        id="x",
        task=Task.SEARCH,
        query="abc def",
        relevant_products=[1],
        structured_intent={"category2": category, "price_band": band, "min_recommend_rate": rate},
        provenance=Provenance(source="template"),
    )


def test_gold_filters_from_intent():
    assert gold_filters(_item("cheap", 0.85)) == ExtractedFilters(
        category="لاک ناخن", cheap=True, satisfaction="high"
    )
    assert gold_filters(_item(None, 0.7)) == ExtractedFilters(
        category="لاک ناخن", cheap=False, satisfaction="normal"
    )


def test_rule_extract_detects_price_and_satisfaction():
    cheap = rule_extract("پوشک بچه\u200cی ارزون می\u200cخوام که خریدارا ازش راضی باشن")
    assert cheap.cheap is True and cheap.satisfaction == "normal"
    strong = rule_extract("ساعت زنانه یا مردانه می\u200cخوام که خریدارها ازش خیلی راضی باشن")
    assert strong.cheap is False and strong.satisfaction == "high"
    assert rule_extract("کیف سفری که گرون نباشه").cheap is True
    assert rule_extract("یه خودکار عالی").satisfaction == "high"


def test_rule_extract_keeps_the_query_as_category_phrase():
    assert rule_extract("لاک ناخن ارزان").category == "لاک ناخن ارزان"


def test_category_index_ranks_by_overlap():
    index = CategoryIndex(NAMES)
    assert index.rank("پوشک بچه ارزون", 3)[0] == "پوشک کودک و نوزاد"
    assert index.rank("zzz", 3) == []


def test_score_extraction_counts_invalid_as_wrong():
    index = CategoryIndex(NAMES)
    golds = {
        "a": ExtractedFilters(category="پوشک کودک و نوزاد", cheap=True, satisfaction="high"),
        "b": ExtractedFilters(category="لاک ناخن", cheap=False, satisfaction="normal"),
        "c": ExtractedFilters(category="کیف و کوله سفری", cheap=False, satisfaction="normal"),
    }
    predictions = {
        "a": ExtractedFilters(category="پوشک", cheap=True, satisfaction="high"),
        "b": ExtractedFilters(category="لاک", cheap=True, satisfaction="normal"),
        "c": None,
    }

    scores = score_extraction(predictions, golds, index)

    assert scores["n"] == 3
    assert scores["valid_rate"] == pytest.approx(2 / 3)
    assert scores["cheap_acc"] == pytest.approx(1 / 3)
    assert scores["satisfaction_acc"] == pytest.approx(2 / 3)
    assert scores["category_hit@1"] == pytest.approx(2 / 3)
    assert scores["category_hit@3"] == pytest.approx(2 / 3)
    assert scores["all_correct"] == pytest.approx(1 / 3)


def test_score_extraction_requires_golds():
    with pytest.raises(ValueError):
        score_extraction({}, {}, CategoryIndex(NAMES))
