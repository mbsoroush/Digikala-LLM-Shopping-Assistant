"""Compare two products on one question, each side answered from its own reviews only.

There is no free-form verdict: every statement comes from the grounded answer of one
product and cites that product's reviews. A side without enough information abstains, and
the comparison reports which product is missing it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from digikala_assistant.generation.aspect import AspectQuestion
from digikala_assistant.generation.grounded import (
    Generation,
    generate,
    render_answer,
    verify,
)
from digikala_assistant.llm.types import LLMClient
from digikala_assistant.retrieval.hybrid import HybridReviewRetriever

SideState = Literal["answered", "abstained", "failed"]
Status = Literal["both_answered", "one_abstained", "both_abstained", "incomplete"]

NO_REVIEWS = '{"abstain": true, "claims": []}'


@dataclass(frozen=True)
class Side:
    product_id: int
    generation: Generation
    top_similarity: float

    @property
    def state(self) -> SideState:
        answer = self.generation.answer
        if answer is None or not self.generation.verdict.ok:
            return "failed"
        return "abstained" if answer.abstain else "answered"


@dataclass(frozen=True)
class Comparison:
    question: str
    sides: tuple[Side, Side]
    aspect: str | None = None

    @property
    def status(self) -> Status:
        states = [side.state for side in self.sides]
        if "failed" in states:
            return "incomplete"
        return ("both_abstained", "one_abstained", "both_answered")[states.count("answered")]

    @property
    def missing_information(self) -> list[int]:
        return [side.product_id for side in self.sides if side.state == "abstained"]


def _answer_side(
    client: LLMClient,
    retriever: HybridReviewRetriever,
    system_prompt: str,
    question: str,
    product_id: int,
    k: int,
    depth: int,
) -> Side:
    found = retriever.retrieve(product_id, question, k, depth)
    if not found.chunks:
        answer, verdict = verify(NO_REVIEWS, 0)
        return Side(
            product_id, Generation(NO_REVIEWS, answer, verdict, (), 0.0, 0, 0), float("-inf")
        )
    context = [(chunk.comment_id, chunk.text) for chunk in found.chunks]
    generation = generate(client, question, context, system_prompt)
    return Side(product_id, generation, found.top_similarity)


def compare_products(
    client: LLMClient,
    retriever: HybridReviewRetriever,
    system_prompt: str,
    question: str,
    product_ids: tuple[int, int],
    k: int = 5,
    depth: int = 30,
) -> Comparison:
    if product_ids[0] == product_ids[1]:
        raise ValueError("a comparison needs two different products")
    first, second = (
        _answer_side(client, retriever, system_prompt, question, pid, k, depth)
        for pid in product_ids
    )
    return Comparison(question, (first, second))


def render_comparison(comparison: Comparison, labels: Sequence[str]) -> str:
    lines = [comparison.question]
    for label, side in zip(labels, comparison.sides, strict=True):
        lines.append(f"{label}:")
        text = "(no valid answer)" if side.state == "failed" else render_answer(side.generation)
        lines += [f"  {line}" for line in text.split("\n")]
    return "\n".join(lines)


def compare_by_aspect(
    rewrite: Callable[[str], AspectQuestion | None],
    client: LLMClient,
    retriever: HybridReviewRetriever,
    system_prompt: str,
    question: str,
    product_ids: tuple[int, int],
    k: int = 5,
    depth: int = 30,
) -> Comparison | None:
    """Ask each product about the aspect the shopper named; None when no aspect was named.

    A failed rewrite falls back to the original question.
    """
    asked = rewrite(question)
    if asked is None:
        comparison = compare_products(
            client, retriever, system_prompt, question, product_ids, k, depth
        )
        return Comparison(question, comparison.sides)
    if not asked.aspect or not asked.question:
        return None
    comparison = compare_products(
        client, retriever, system_prompt, asked.question, product_ids, k, depth
    )
    return Comparison(question, comparison.sides, aspect=asked.aspect)
