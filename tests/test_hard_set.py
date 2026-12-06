import json
from collections import Counter
from pathlib import Path

import pytest

from digikala_assistant.evaluation.extraction import CategoryIndex, ExtractedFilters
from digikala_assistant.evaluation.extraction_hard import load_hard_set, score_hard
from digikala_assistant.evaluation.schema import load_items

ROOT = Path(__file__).resolve().parents[1]
HARD = ROOT / "evals/golden/hard_extraction.json"
CANDIDATES = ROOT / "evals/golden/candidates/search.jsonl"
PARAPHRASES = ROOT / "evals/golden/paraphrases.json"
TAGS = {
    "indirect_price",
    "negated_price",
    "strong_no_marker",
    "intensifier_trap",
    "synonym",
    "question_form",
    "noisy_context",
    "out_of_scope",
}
KEYS = {"id", "query", "category", "cheap", "satisfaction", "tags"}


def _item(query, category, cheap, satisfaction, tags):
    return {
        "query": query,
        "category": category,
        "cheap": cheap,
        "satisfaction": satisfaction,
        "tags": tags,
    }


def test_hard_set_structure():
    items = load_hard_set(HARD)
    assert len(items) >= 40
    assert len({item["id"] for item in items}) == len(items)
    for item in items:
        assert set(item) == KEYS, item["id"]
        assert isinstance(item["cheap"], bool), item["id"]
        assert item["satisfaction"] in {"normal", "high"}, item["id"]
        assert item["tags"] and set(item["tags"]) <= TAGS, item["id"]


def test_categories_exist_in_candidates():
    known = {item.structured_intent["category2"] for item in load_items(CANDIDATES)}
    for item in load_hard_set(HARD):
        assert item["category"] is None or item["category"] in known, item["id"]


def test_queries_are_new_and_unique():
    queries = [item["query"] for item in load_hard_set(HARD)]
    existing = {item.query for item in load_items(CANDIDATES)}
    rewrites = json.loads(PARAPHRASES.read_text(encoding="utf-8"))
    existing |= {text for texts in rewrites.values() for text in texts}
    assert len(queries) == len(set(queries))
    assert not set(queries) & existing


def test_every_tag_is_covered():
    counts = Counter(tag for item in load_hard_set(HARD) for tag in item["tags"])
    assert set(counts) == TAGS
    assert min(counts.values()) >= 3


def test_score_hard_per_tag_and_abstention():
    index = CategoryIndex(["لاک ناخن", "چمدان"])
    items = [
        _item("q1", "لاک ناخن", True, "normal", ["a"]),
        _item("q2", None, False, "normal", ["a", "b"]),
    ]

    def predict(query):
        if query == "q1":
            return ExtractedFilters(category="لاک", cheap=True, satisfaction="normal")
        return ExtractedFilters(category="موبایل", cheap=False, satisfaction="high")

    scores = score_hard(items, predict, index)

    assert scores["overall"]["n"] == 2
    assert scores["overall"]["category"] == 1.0
    assert scores["overall"]["cheap"] == 1.0
    assert scores["overall"]["satisfaction"] == pytest.approx(0.5)
    assert scores["overall"]["all"] == pytest.approx(0.5)
    assert scores["a"]["n"] == 2
    assert scores["b"]["all"] == 0.0


def test_score_hard_requires_items():
    with pytest.raises(ValueError):
        score_hard([], lambda query: None, CategoryIndex(["لاک ناخن"]))


def test_score_hard_counts_missing_predictions_as_wrong():
    index = CategoryIndex(["لاک ناخن"])
    items = [_item("q1", "لاک ناخن", True, "normal", ["a"])]

    scores = score_hard(items, lambda query: None, index)

    assert scores["overall"]["all"] == 0.0
    assert scores["overall"]["cheap"] == 0.0
    assert scores["a"]["n"] == 1
