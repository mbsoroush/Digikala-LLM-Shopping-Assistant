"""Agent graph: classify a request and route it to review QA, comparison or product search.

Review questions need exactly one selected product and comparisons exactly two; otherwise
the agent asks for a selection instead of guessing. Tools are plain functions injected from
outside, so the graph can be tested without a model or data.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from digikala_assistant.generation.compare import Comparison, render_comparison
from digikala_assistant.generation.grounded import Generation, render_answer
from digikala_assistant.search.product_search import SearchResult

Intent = Literal["review_qa", "compare", "search", "unsupported"]
INTENTS = ("review_qa", "compare", "search", "unsupported")

CLARIFY_QA = "برای پاسخ به این سؤال، یک محصول را انتخاب کنید."
CLARIFY_COMPARE = "برای مقایسه، دو محصول را انتخاب کنید."
UNSUPPORTED = "این درخواست در حال حاضر پشتیبانی نمی‌شود."
NO_ANSWER = "پاسخی تولید نشد."
SIDE_LABELS = ("محصول اول", "محصول دوم")
DROPPED_TEXT = {"satisfaction": "رضایت خریداران", "cheap": "قیمت پایین"}
SEARCH_MESSAGES = {
    "no_match": "محصولی با این شرایط پیدا نشد.",
    "out_of_scope": "این دسته از محصولات پشتیبانی نمی‌شود.",
    "extraction_failed": "درخواست قابل پردازش نبود.",
}


class AgentState(TypedDict, total=False):
    query: str
    product_ids: list[int]
    intent: str
    reply: str
    detail: Any


@dataclass(frozen=True)
class AgentTools:
    classify: Callable[[str], Intent]
    answer: Callable[[str, int], Generation]
    compare: Callable[[str, tuple[int, int]], Comparison]
    search: Callable[[str], SearchResult]


def render_search(result: SearchResult) -> str:
    if result.status not in ("ok", "relaxed"):
        return SEARCH_MESSAGES[result.status]
    lines = [f"{result.n_matches} محصول پیدا شد. بهترین‌ها:"]
    lines += [str(product_id) for product_id in result.product_ids]
    if result.dropped:
        dropped = "، ".join(DROPPED_TEXT[name] for name in result.dropped)
        lines.append(f"شرط‌های حذف‌شده: {dropped}")
    return "\n".join(lines)


def next_step(state: AgentState) -> str:
    intent = state["intent"]
    count = len(state.get("product_ids", []))
    if intent == "review_qa":
        return "review_qa" if count == 1 else "clarify"
    if intent == "compare":
        return "compare" if count == 2 else "clarify"
    return "search" if intent == "search" else "unsupported"


def build_graph(tools: AgentTools):
    def classify(state: AgentState) -> AgentState:
        return {"intent": tools.classify(state["query"])}

    def review_qa(state: AgentState) -> AgentState:
        generation = tools.answer(state["query"], state["product_ids"][0])
        usable = generation.answer is not None and generation.verdict.ok
        reply = render_answer(generation) if usable else NO_ANSWER
        return {"reply": reply, "detail": generation}

    def compare(state: AgentState) -> AgentState:
        first, second = state["product_ids"]
        comparison = tools.compare(state["query"], (first, second))
        return {"reply": render_comparison(comparison, SIDE_LABELS), "detail": comparison}

    def search(state: AgentState) -> AgentState:
        result = tools.search(state["query"])
        return {"reply": render_search(result), "detail": result}

    def clarify(state: AgentState) -> AgentState:
        return {"reply": CLARIFY_QA if state["intent"] == "review_qa" else CLARIFY_COMPARE}

    def unsupported(_state: AgentState) -> AgentState:
        return {"reply": UNSUPPORTED}

    builder = StateGraph(AgentState)
    destinations = ["review_qa", "compare", "search", "clarify", "unsupported"]
    nodes = (review_qa, compare, search, clarify, unsupported)
    builder.add_node("classify", classify)
    for node in nodes:
        builder.add_node(node.__name__, node)
        builder.add_edge(node.__name__, END)
    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", next_step, destinations)
    return builder.compile()
