import pytest

from digikala_assistant.evaluation.review_retrieval import (
    ranked_comments,
    run_config,
    score_config,
)
from digikala_assistant.evaluation.schema import GoldenItem, Provenance, ReviewJudgment, Task
from digikala_assistant.retrieval.reviews import ReviewIndex, chunks_from_rows


def _index():
    rows = [
        (1, 1, None, "نشت بد. نشت بد. نشت بد. نشت بد.", None, None, 3.0, "no_idea", 0),
        (2, 1, None, "نشت", None, None, 5.0, "recommended", 0),
        (3, 1, None, "کیفیت خوب", None, None, 5.0, "recommended", 0),
    ]
    return ReviewIndex().fit_chunks(chunks_from_rows(rows, max_chars=16))


def _qa_item(item_id, query, judgments, answerable):
    return GoldenItem(
        id=item_id,
        task=Task.REVIEW_QA,
        query=query,
        product_ids=[1],
        relevant_reviews=[ReviewJudgment(comment_id=c, grade=g) for c, g in judgments],
        reference_answer={"answerable": answerable},
        provenance=Provenance(source="llm_annotated"),
    )


def test_ranked_comments_merges_chunks_of_one_review_and_respects_top_k():
    index = _index()

    ranked = ranked_comments(index, 1, "نشت", 0.0, 5)

    assert sorted(ranked) == [1, 2]
    assert len(ranked_comments(index, 1, "نشت", 0.0, 1)) == 1


def test_run_config_returns_nothing_for_unmatched_queries():
    index = _index()
    items = [
        _qa_item("a", "نشت", [(1, 2)], True),
        _qa_item("u", "ناشناخته", [], False),
    ]

    run = run_config(index, items, 0.0, 5)

    assert set(run["a"]) == {1, 2}
    assert run["u"] == []


def test_score_config_metrics_and_abstention():
    answerable = [_qa_item("a", "نشت", [(1, 2), (2, 1)], True)]
    unanswerable = [_qa_item("u", "ناشناخته", [], False)]

    perfect = score_config({"a": [1, 2], "u": []}, answerable, unanswerable)
    assert perfect["per_query"]["a"]["ndcg@5"] == pytest.approx(1.0)
    assert perfect["per_query"]["a"]["recall@5"] == pytest.approx(1.0)
    assert perfect["direct"]["a"]["recall@5"] == pytest.approx(1.0)
    assert perfect["abstain_unanswerable"] == 1.0
    assert perfect["abstain_answerable"] == 0.0

    poor = score_config({"a": [2, 9], "u": [5]}, answerable, unanswerable)
    assert poor["per_query"]["a"]["recall@5"] == pytest.approx(0.5)
    assert poor["per_query"]["a"]["mrr"] == pytest.approx(1.0)
    assert poor["direct"]["a"]["recall@5"] == pytest.approx(0.0)
    assert poor["abstain_unanswerable"] == 0.0
