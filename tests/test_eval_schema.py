import pytest
from pydantic import ValidationError

from digikala_assistant.evaluation.schema import (
    GoldenItem,
    Provenance,
    ReviewJudgment,
    Task,
    assign_split,
    load_items,
    review_qrels,
    save_items,
)

HUMAN = Provenance(source="human", verified_by="me")


def _item(item_id="q1", task=Task.SEARCH, **kwargs):
    return GoldenItem(id=item_id, task=task, query="یه کیف سبک می‌خوام", provenance=HUMAN, **kwargs)


def test_assign_split_is_deterministic_and_balanced():
    ids = [f"item-{i}" for i in range(1000)]
    first = [assign_split(i) for i in ids]
    assert first == [assign_split(i) for i in ids]
    assert 400 <= first.count("test") <= 600


def test_review_qa_needs_exactly_one_product():
    with pytest.raises(ValidationError):
        _item(task=Task.REVIEW_QA)
    with pytest.raises(ValidationError):
        _item(task=Task.REVIEW_QA, product_ids=[1, 2])
    assert _item(task=Task.REVIEW_QA, product_ids=[1]).product_ids == [1]


def test_compare_needs_two_products():
    with pytest.raises(ValidationError):
        _item(task=Task.COMPARE, product_ids=[1])
    assert len(_item(task=Task.COMPARE, product_ids=[1, 2]).product_ids) == 2


def test_review_judgment_validation():
    with pytest.raises(ValidationError):
        ReviewJudgment(comment_id=1, grade=3)
    with pytest.raises(ValidationError):
        _item(
            relevant_reviews=[
                ReviewJudgment(comment_id=5, grade=1),
                ReviewJudgment(comment_id=5, grade=2),
            ]
        )


def test_roundtrip_preserves_persian(tmp_path):
    items = [_item("b"), _item("a", relevant_reviews=[ReviewJudgment(comment_id=1, grade=2)])]
    path = tmp_path / "golden" / "items.jsonl"
    save_items(items, path)
    assert "کیف" in path.read_text(encoding="utf-8")
    loaded = load_items(path)
    assert [item.id for item in loaded] == ["a", "b"]
    assert loaded[0].relevant_reviews[0].grade == 2


def test_load_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "items.jsonl"
    line = _item("same").model_dump_json()
    path.write_text(line + "\n" + line + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_items(path)


def test_review_qrels():
    items = [
        _item(
            "q1",
            relevant_reviews=[
                ReviewJudgment(comment_id=1, grade=2),
                ReviewJudgment(comment_id=2, grade=0),
            ],
        ),
        _item("q2"),
    ]
    assert review_qrels(items) == {"q1": {1: 2, 2: 0}, "q2": {}}


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        GoldenItem(id="x", task=Task.SEARCH, query="abc def", provenance=HUMAN, bogus=1)
