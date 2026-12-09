import pytest
from pydantic import ValidationError

from digikala_assistant.evaluation.review_qa_import import (
    build_items,
    merge_grades,
    review_qa_splits,
)
from digikala_assistant.evaluation.schema import GoldenItem, Provenance, Task

FIRST = {
    "batch": 1,
    "products": {
        "B1P1": {
            "questions": [
                {
                    "id": "B1P1-Q1",
                    "text": "سؤال",
                    "kind": "answerable",
                    "grade2": [1],
                    "grade1": [2],
                    "basis": "b",
                },
                {
                    "id": "B1P1-Q2",
                    "text": "سؤال دو",
                    "kind": "unanswerable",
                    "grade2": [],
                    "grade1": [],
                    "basis": "none",
                },
            ]
        }
    },
}
SECOND = {"B1P1-Q1": ([1, 3], []), "B1P1-Q2": ([], [])}
MAPPING = {"B1P1": {"product_id": 77, "reviews": {"1": 101, "2": 102, "3": 103}}}


def test_merge_grades_min_max_and_overrides():
    assert merge_grades([2, 1, 0], [2, 0, 2], None, "min") == [2, 0, 0]
    assert merge_grades([2, 1, 0], [2, 0, 2], None, "max") == [2, 1, 2]
    assert merge_grades([2, 1, 0], [2, 0, 2], {3: 1}, "min") == [2, 0, 1]
    with pytest.raises(ValueError):
        merge_grades([1], [1], None, "mean")


def test_build_items_maps_comment_ids_and_provenance():
    adjudication = {"overrides": {"B1P1-Q1": {"3": 1}}}

    items = build_items(FIRST, SECOND, adjudication, MAPPING, "min")

    by_id = {item.id: item for item in items}
    answerable = by_id["qa-B1P1-Q1"]
    assert answerable.task is Task.REVIEW_QA
    assert answerable.product_ids == [77]
    assert [(j.comment_id, j.grade) for j in answerable.relevant_reviews] == [(101, 2), (103, 1)]
    assert answerable.reference_answer["answerable"] is True
    assert (answerable.reference_answer["grade2"], answerable.reference_answer["grade1"]) == (1, 1)
    assert answerable.provenance.source == "llm_annotated"


def test_build_items_max_rule_and_unanswerable_items():
    items = build_items(FIRST, SECOND, None, MAPPING, "max")

    by_id = {item.id: item for item in items}
    graded = [(j.comment_id, j.grade) for j in by_id["qa-B1P1-Q1"].relevant_reviews]
    assert graded == [(101, 2), (102, 1), (103, 2)]
    assert by_id["qa-B1P1-Q2"].relevant_reviews == []
    assert by_id["qa-B1P1-Q2"].reference_answer["answerable"] is False


def test_build_items_rejects_unknown_ids_and_missing_questions():
    with pytest.raises(ValueError):
        build_items(FIRST, SECOND, {"overrides": {"B9P9-Q1": {"1": 1}}}, MAPPING)
    with pytest.raises(ValueError):
        build_items(FIRST, {"B1P1-Q1": ([], [])}, None, MAPPING)


def _item(product_id, number):
    return GoldenItem(
        id=f"qa-P{product_id}-Q{number}",
        task=Task.REVIEW_QA,
        query="سؤال تست",
        product_ids=[product_id],
        provenance=Provenance(source="llm_annotated"),
    )


def test_review_qa_splits_are_balanced_grouped_and_deterministic():
    items = [_item(pid, number) for pid in (1, 2, 3, 4) for number in (1, 2)]

    splits = review_qa_splits(items)

    assert splits == review_qa_splits(items)
    assert sum(value == "test" for value in splits.values()) == 4
    for pid in (1, 2, 3, 4):
        assert splits[f"qa-P{pid}-Q1"] == splits[f"qa-P{pid}-Q2"]


def test_provenance_accepts_llm_annotated_only_from_the_allowed_values():
    assert Provenance(source="llm_annotated", generator="x").source == "llm_annotated"
    with pytest.raises(ValidationError):
        Provenance(source="robot")
