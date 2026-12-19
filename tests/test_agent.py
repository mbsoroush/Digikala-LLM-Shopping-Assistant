from digikala_assistant.analytics.flow import AnalyticsAnswer
from digikala_assistant.generation.compare import Comparison, Side
from digikala_assistant.generation.grounded import Generation, verify
from digikala_assistant.graph.agent import (
    ASPECT_HINT,
    CLARIFY_COMPARE,
    CLARIFY_QA,
    UNSUPPORTED,
    AgentTools,
    build_graph,
)
from digikala_assistant.search.product_search import SearchResult

ANSWER = '{"abstain": false, "claims": [{"text": "claim text", "review_ids": [1]}]}'


def _generation(product_id: int) -> Generation:
    answer, verdict = verify(ANSWER, 1)
    return Generation(ANSWER, answer, verdict, (product_id * 10,), 0.1, 0, 0)


def _run(intent, product_ids):
    calls = []

    def answer(question, product_id):
        calls.append(("answer", product_id))
        return _generation(product_id)

    def compare(question, ids):
        calls.append(("compare", ids))
        sides = (Side(ids[0], _generation(ids[0]), 0.0), Side(ids[1], _generation(ids[1]), 0.0))
        return Comparison(question, sides)

    def search(query):
        calls.append(("search", query))
        return SearchResult("ok", None, "cat", (5, 6), 2)

    tools = AgentTools(lambda query: intent, answer, compare, search)
    state = build_graph(tools).invoke({"query": "q", "product_ids": product_ids})
    return state, calls


def test_review_question_with_one_product_is_answered():
    state, calls = _run("review_qa", [7])
    assert calls == [("answer", 7)]
    assert "claim text" in state["reply"]


def test_review_question_without_a_product_asks_for_one():
    state, calls = _run("review_qa", [])
    assert calls == [] and state["reply"] == CLARIFY_QA


def test_comparison_with_two_products_runs_both_sides():
    state, calls = _run("compare", [1, 2])
    assert calls == [("compare", (1, 2))]
    assert "محصول اول" in state["reply"] and "محصول دوم" in state["reply"]


def test_comparison_with_one_product_asks_for_two():
    state, calls = _run("compare", [1])
    assert calls == [] and state["reply"] == CLARIFY_COMPARE


def test_search_does_not_need_selected_products():
    state, calls = _run("search", [])
    assert calls == [("search", "q")]
    assert "2 محصول" in state["reply"] and "5" in state["reply"]


def test_unsupported_intent_calls_no_tool():
    state, calls = _run("unsupported", [1, 2])
    assert calls == [] and state["reply"] == UNSUPPORTED


def test_comparison_where_both_sides_abstain_asks_for_an_aspect():
    answer, verdict = verify('{"abstain": true, "claims": []}', 0)
    generation = Generation("", answer, verdict, (), 0.0, 0, 0)

    def compare(question, ids):
        sides = (Side(ids[0], generation, 0.0), Side(ids[1], generation, 0.0))
        return Comparison(question, sides)

    nothing = SearchResult("no_match", None, None, ())
    tools = AgentTools(lambda query: "compare", lambda q, p: generation, compare, lambda q: nothing)
    state = build_graph(tools).invoke({"query": "q", "product_ids": [1, 2]})
    assert ASPECT_HINT in state["reply"]


def test_analytics_intent_runs_the_analytics_tool_and_needs_no_product():
    calls = []

    def analytics(query):
        calls.append(query)
        return AnalyticsAnswer("analytics reply")

    nothing = SearchResult("no_match", None, None, ())
    generation = _generation(1)
    tools = AgentTools(
        lambda query: "analytics",
        lambda q, p: generation,
        lambda q, ids: None,
        lambda q: nothing,
        analytics=analytics,
    )
    state = build_graph(tools).invoke({"query": "q", "product_ids": []})
    assert calls == ["q"] and state["reply"] == "analytics reply"


def test_analytics_intent_without_a_tool_is_unsupported():
    nothing = SearchResult("no_match", None, None, ())
    tools = AgentTools(
        lambda query: "analytics",
        lambda q, p: None,
        lambda q, ids: None,
        lambda q: nothing,
    )
    state = build_graph(tools).invoke({"query": "q", "product_ids": []})
    assert state["reply"] == UNSUPPORTED
