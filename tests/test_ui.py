from digikala_assistant.analytics.extract import AnalyticsRequest
from digikala_assistant.analytics.flow import AnalyticsAnswer
from digikala_assistant.generation.compare import Comparison, Side
from digikala_assistant.generation.grounded import Generation, verify
from digikala_assistant.search.product_search import SearchResult
from digikala_assistant.ui import (
    describe,
    detail_comment_ids,
    evidence,
    usage_delta,
    usage_total,
)

ANSWER = '{"abstain": false, "claims": [{"text": "claim", "review_ids": [1, 2]}]}'
ABSTAIN = '{"abstain": true, "claims": []}'


def _generation(text: str = ANSWER, ids=(101, 202)) -> Generation:
    answer, verdict = verify(text, len(ids))
    return Generation(text, answer, verdict, tuple(ids), 0.1, 0, 0)


def test_usage_is_summed_over_tasks_and_differenced():
    summary = {
        "qa": {"requests": 2, "input_tokens": 100, "output_tokens": 10, "latency_p50_s": 1.0},
        "route": {"requests": 1, "input_tokens": 50, "output_tokens": 5},
    }
    before = usage_total(summary)
    assert before == {"requests": 3, "input_tokens": 150, "output_tokens": 15}
    summary["qa"] = {"requests": 3, "input_tokens": 180, "output_tokens": 22}
    delta = usage_delta(before, usage_total(summary))
    assert delta == {"requests": 1, "input_tokens": 80, "output_tokens": 12}


def test_evidence_maps_local_review_numbers_to_comment_ids_and_texts():
    generation = _generation()
    assert detail_comment_ids(generation) == [101, 202]
    items = evidence(generation, {101: "first", 202: "second"})
    assert items[0].claim == "claim"
    assert items[0].reviews == ((101, "first"), (202, "second"))


def test_abstained_answer_has_no_evidence():
    generation = _generation(ABSTAIN)
    assert evidence(generation, {}) == [] and detail_comment_ids(generation) == []


def test_comparison_evidence_is_labeled_per_side():
    first, second = _generation(ids=(1, 2)), _generation(ids=(3, 4))
    comparison = Comparison("q", (Side(10, first, 0.0), Side(20, second, 0.0)))
    assert detail_comment_ids(comparison) == [1, 2, 3, 4]
    labels = [item.label for item in evidence(comparison, {})]
    assert labels == ["محصول اول", "محصول دوم"]


def test_describe_search_and_analytics_details():
    search = SearchResult("relaxed", None, "cat", (1,), 1, ("satisfaction",))
    assert describe(search) == ["status: relaxed", "category: cat", "dropped: satisfaction"]
    request = AnalyticsRequest(kind="top_brands", category="cat")
    assert describe(AnalyticsAnswer("reply", request)) == ["kind: top_brands", "category: cat"]
    assert describe("anything else") == []
