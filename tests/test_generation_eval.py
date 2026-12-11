import pytest

from digikala_assistant.evaluation.generation_eval import (
    random_context,
    score_generations,
    timing_summary,
)
from digikala_assistant.evaluation.schema import GoldenItem, Provenance, ReviewJudgment, Task
from digikala_assistant.generation.grounded import Generation, Verdict
from digikala_assistant.retrieval.reviews import Chunk


def _item(item_id, answerable, judgments=()):
    return GoldenItem(
        id=item_id,
        task=Task.REVIEW_QA,
        query="سؤال تست",
        product_ids=[1],
        relevant_reviews=[ReviewJudgment(comment_id=c, grade=g) for c, g in judgments],
        reference_answer={"answerable": answerable},
        provenance=Provenance(source="llm_annotated"),
    )


def _generation(cited=(), abstained=False, parsed=True, latency=1.0):
    verdict = Verdict(parsed, abstained, len(cited), tuple(cited), (), 0, ())
    return Generation("{}", None, verdict, (10, 20, 30), latency, 100, 20)


def test_score_generations_counts_answers_citations_and_abstention():
    records = [
        (_item("a1", True, [(10, 2), (20, 1)]), _generation(cited=(1, 2))),
        (_item("a2", True, [(10, 2)]), _generation(cited=(2, 3))),
        (_item("a3", True, [(10, 2)]), _generation(abstained=True)),
        (_item("a4", True, [(10, 2)]), _generation(parsed=False)),
        (_item("u1", False), _generation(abstained=True)),
        (_item("u2", False), _generation(cited=(1,))),
    ]

    stats = score_generations(records)

    assert stats["n"] == 6 and stats["parsed"] == 5 and stats["format_ok"] == 5
    assert stats["answerable"] == 4 and stats["answered"] == 2
    assert stats["abstained_answerable"] == 1
    assert stats["unanswerable"] == 2 and stats["abstained_unanswerable"] == 1
    assert stats["cited"] == 4 and stats["cited_relevant"] == 2 and stats["cited_direct"] == 1
    assert stats["citation_precision"] == pytest.approx(0.5)
    assert stats["invalid_ids"] == 0


def test_random_context_is_deterministic_and_stays_inside_the_product():
    first_parts = [Chunk(c * 100, c, 1, 0, f"t{c}", None, None, 0) for c in range(1, 9)]
    later_part = Chunk(901, 9, 1, 1, "later part", None, None, 0)
    other_product = [Chunk(5000, 50, 2, 0, "other", None, None, 0)]
    by_product = {1: [*first_parts, later_part], 2: other_product}
    item = _item("a1", True)

    first = random_context(item, by_product, 3, 7)
    again = random_context(item, by_product, 3, 7)

    assert [c.comment_id for c in first] == [c.comment_id for c in again]
    assert len(first) == 3 and len({c.comment_id for c in first}) == 3
    assert all(c.part == 0 and c.product_id == 1 for c in first)
    assert len(random_context(item, by_product, 50, 7)) == 8


def test_timing_summary_ignores_failed_calls():
    failed = Generation("", None, Verdict(False, False, 0, (), (), 0, ()), (), 0.0, 0, 0, "X")
    generations = [_generation(latency=1.0), _generation(latency=3.0), failed]

    summary = timing_summary(generations)

    assert summary["requests"] == 3 and summary["errors"] == 1
    assert summary["latency_p50_s"] == 1.0
    assert summary["latency_p95_s"] == 3.0
    assert summary["mean_input_tokens"] == pytest.approx(100.0)
