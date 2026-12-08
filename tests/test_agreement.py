import pytest

from digikala_assistant.evaluation.agreement import (
    cohens_kappa,
    compare_batch,
    grade_vector,
    load_json_lenient,
    normalize_second,
    parse_batch_text,
)


def test_kappa_known_value():
    first = [0, 0, 1, 1, 2, 2]
    second = [0, 1, 1, 1, 2, 0]
    assert cohens_kappa(first, second) == pytest.approx(0.5)


def test_kappa_perfect_and_degenerate_cases():
    assert cohens_kappa([0, 1, 2], [0, 1, 2]) == pytest.approx(1.0)
    assert cohens_kappa([1, 1, 1], [1, 1, 1]) == pytest.approx(1.0)
    assert cohens_kappa([1, 1], [2, 2]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        cohens_kappa([1], [1, 2])
    with pytest.raises(ValueError):
        cohens_kappa([], [])


def test_grade_vector_handles_overlap_and_out_of_range():
    grades, problems = grade_vector(5, [2, 5], [1, 2])
    assert grades == [1, 2, 0, 0, 2]
    assert problems == []
    _, problems = grade_vector(3, [4], [0])
    assert len(problems) == 2


def test_normalize_second_accepts_nested_and_flat_shapes():
    nested = {"B1P1": {"Q1": {"grade2": [1], "grade1": ["2"]}, "Q2": {"grade2": []}}}
    flat = {"B1P1-Q1": {"grade2": [1], "grade1": [2]}}
    assert normalize_second(nested) == {"B1P1-Q1": ([1], [2]), "B1P1-Q2": ([], [])}
    assert normalize_second(flat) == {"B1P1-Q1": ([1], [2])}


def test_parse_batch_text():
    text = "### B1P1 | v | c | t\n[1] الف | ب\n[2] ج\n\n### B1P2 | v | c | t\n[1] د\n"
    assert parse_batch_text(text) == {"B1P1": {1: "الف | ب", 2: "ج"}, "B1P2": {1: "د"}}


def test_load_json_lenient_strips_code_fences(tmp_path):
    path = tmp_path / "x.json"
    path.write_text('```json\n{"a": 1}\n```\n', encoding="utf-8")
    assert load_json_lenient(path) == {"a": 1}
    path.write_text('{"b": 2}', encoding="utf-8")
    assert load_json_lenient(path) == {"b": 2}


def test_compare_batch_builds_vectors_and_reports_problems():
    first = {"B1P1-Q1": ([1], [2]), "B1P1-Q2": ([], [])}
    second = {"B1P1-Q1": ([1], []), "B9P9-Q1": ([], [])}

    vectors, problems = compare_batch(first, second, {"B1P1": 3})

    assert vectors == {"B1P1-Q1": ([2, 1, 0], [2, 0, 0])}
    assert any("B1P1-Q2" in problem and "missing" in problem for problem in problems)
    assert any("B9P9-Q1" in problem and "not in the first" in problem for problem in problems)
