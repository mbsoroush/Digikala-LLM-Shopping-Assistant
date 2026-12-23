import json

import pytest

from digikala_assistant.evaluation import ci_gate

FLOOR_MARGIN = 0.05
HINT = (
    "If this change is intended, run "
    "`uv run python -m digikala_assistant.evaluation.ci_gate --update` "
    "and explain the change, and whether it was re-evaluated, in the pull request."
)


@pytest.fixture(scope="module")
def current():
    return ci_gate.compute_manifest()


@pytest.fixture(scope="module")
def committed():
    return json.loads(ci_gate.MANIFEST.read_text("utf-8"))


def test_golden_sets_and_frozen_test_splits_are_unchanged(current, committed):
    assert current["golden"] == committed["golden"], HINT


def test_prompts_few_shot_examples_and_schemas_are_unchanged(current, committed):
    assert current["prompts"] == committed["prompts"], HINT


def test_evaluation_settings_are_unchanged(current, committed):
    assert current["settings"] == committed["settings"], HINT


def test_bm25_retrieval_stays_above_its_recorded_floor(current, committed):
    recorded = committed["bm25_ndcg5_fixture"]
    assert current["bm25_ndcg5_fixture"] >= recorded - FLOOR_MARGIN, HINT


def test_ids_hash_ignores_order_and_detects_a_swapped_id():
    assert ci_gate.ids_hash(["a", "b"]) == ci_gate.ids_hash(["b", "a"])
    assert ci_gate.ids_hash(["a", "b"]) != ci_gate.ids_hash(["a", "c"])


def test_object_hash_changes_when_an_example_changes():
    assert ci_gate.object_hash([["x", 1]]) == ci_gate.object_hash([["x", 1]])
    assert ci_gate.object_hash([["x", 1]]) != ci_gate.object_hash([["x", 2]])
