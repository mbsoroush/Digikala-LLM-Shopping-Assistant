from digikala_assistant.analytics.categories import CategoryAnalytics
from digikala_assistant.analytics.extract import AnalyticsRequest
from digikala_assistant.analytics.flow import FAILED, NOT_COMPUTABLE, AnalyticsFlow
from digikala_assistant.evaluation.candidates import ProductStats


def _p(pid, brand, labeled, rec):
    return ProductStats(pid, "v1", "X", brand, 100, 0.5, labeled, rec, labeled - rec)


STATS = [
    _p(1, "A", 60, 54),
    _p(2, "A", 60, 54),
    _p(3, "B", 100, 80),
    _p(4, "C", 100, 70),
    _p(5, "D", 100, 60),
]


class Categories:
    def rank(self, phrase, top_k=3):
        return ["X"] if phrase == "X" else []


def _flow(request):
    return AnalyticsFlow(CategoryAnalytics(STATS), lambda query: request, Categories())


def test_known_question_is_answered_from_the_tool():
    answer = _flow(AnalyticsRequest(kind="top_brands", category="X")).answer("q")
    assert "A: 90% (120 نظر)" in answer.reply
    assert answer.result is not None and answer.result.status == "ok"


def test_statistics_the_tools_cannot_compute_are_declined():
    answer = _flow(AnalyticsRequest(kind="none", category="X")).answer("q")
    assert answer.reply == NOT_COMPUTABLE and answer.result is None


def test_failed_extraction_and_unknown_category():
    assert _flow(None).answer("q").reply == FAILED
    unknown = _flow(AnalyticsRequest(kind="top_brands", category="Z")).answer("q")
    assert unknown.result is None and unknown.reply != FAILED


def test_unknown_category_reply_repeats_what_was_asked_for():
    answer = _flow(AnalyticsRequest(kind="top_brands", category="Z")).answer("q")
    assert "Z" in answer.reply
