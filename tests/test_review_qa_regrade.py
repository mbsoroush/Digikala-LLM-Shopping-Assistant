from digikala_assistant.evaluation.review_qa_regrade import Regrade


def test_regrade_changes_only_cut_reviews():
    regrade = Regrade(
        cells={"B1P1": [2]},
        first={"B1P1-Q1": ([2], [])},
        second={"B1P1-Q1": ([], [])},
        overrides={},
    )
    a, b, overrides = regrade.apply("B1P1", "B1P1-Q1", [1, 0, 2], [1, 0, 1], {2: 1, 3: 2})
    assert (a, b, overrides) == ([1, 2, 2], [1, 0, 1], {3: 2})
    assert regrade.pending() == ["B1P1-Q1 review 2: claude=2 chatgpt=0"]
