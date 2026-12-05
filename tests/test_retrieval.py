import pytest

from digikala_assistant.evaluation.schema import GoldenItem, Provenance, Task
from digikala_assistant.evaluation.search_baseline import (
    evaluate_bm25,
    evaluate_random,
    select_items,
)
from digikala_assistant.retrieval.bm25 import BM25Index
from digikala_assistant.retrieval.text import normalize, tokenize

IDS = [1, 2, 3, 4]
DOCS = ["red bag", "blue bag", "red pen", "blue pen"]


def _index(docs, **kwargs):
    index = BM25Index(**kwargs)
    index.fit(list(range(len(docs))), [doc.split() for doc in docs])
    return index


def _item(item_id, query="bag", gold=(1,)):
    return GoldenItem(
        id=item_id,
        task=Task.SEARCH,
        query=query,
        relevant_products=list(gold),
        provenance=Provenance(source="template"),
    )


def test_normalize_unifies_letters_digits_and_zwnj():
    raw = (
        "\u064a\u0643 \u06f1\u06f2 \u0663 "
        "\u0646\u0648\u0634\u06cc\u062f\u0646\u06cc\u200c\u0647\u0627\u06cc"
    )
    expected = "\u06cc\u06a9 12 3 \u0646\u0648\u0634\u06cc\u062f\u0646\u06cc \u0647\u0627\u06cc"
    assert normalize(raw) == expected


def test_normalize_strips_diacritics():
    assert normalize("\u06a9\u0650\u062a\u0627\u0628") == "\u06a9\u062a\u0627\u0628"


def test_tokenize_splits_on_punctuation_and_lowercases():
    assert tokenize("Cheap-Bag, 12 x!") == ["cheap", "bag", "12", "x"]


def test_bm25_ranks_matches_and_skips_non_matches():
    index = _index(["a b", "a c", "d"])
    assert [doc for doc, _ in index.search(["b"], 10)] == [0]
    assert [doc for doc, _ in index.search(["a"], 10)] == [0, 1]


def test_documents_matching_more_query_terms_rank_first():
    index = _index(["a b", "a c", "a d", "e"])
    ranked = [doc for doc, _ in index.search(["a", "b"], 10)]
    assert ranked[0] == 0
    assert set(ranked) == {0, 1, 2}


def test_shorter_documents_score_higher_for_equal_term_frequency():
    index = _index(["a", "a x y z"])
    ranked = index.search(["a"], 10)
    assert [doc for doc, _ in ranked] == [0, 1]
    assert ranked[0][1] > ranked[1][1]


def test_top_k_and_empty_queries():
    index = _index(["a", "a", "a"])
    assert len(index.search(["a"], 2)) == 2
    assert index.search([], 5) == []
    assert index.search(["zzz"], 5) == []


def test_fit_validates_input():
    with pytest.raises(ValueError):
        BM25Index().fit([], [])
    with pytest.raises(ValueError):
        BM25Index().fit([1, 2], [["a"]])


def test_select_items_partitions_by_split():
    items = [_item(f"item-{i}") for i in range(50)]
    dev = select_items(items, "dev")
    test = select_items(items, "test")
    assert len(dev) + len(test) == 50
    assert {item.id for item in dev}.isdisjoint({item.id for item in test})
    assert len(select_items(items, "all")) == 50
    with pytest.raises(ValueError):
        select_items(items, "train")


def test_evaluate_bm25_finds_category_matches():
    items = [_item("q1", "bag", (1, 2)), _item("q2", "pen", (3, 4))]
    result = evaluate_bm25(items, IDS, DOCS, top_k=2, ks=(2,))
    assert result["recall@2"] == 1.0
    assert result["mrr"] == 1.0
    assert result["n_queries"] == 2


def test_evaluate_random_is_reproducible():
    items = [_item("q1", "bag", (1, 2)), _item("q2", "pen", (3, 4))]
    first = evaluate_random(items, IDS, seed=3, top_k=2, ks=(2,))
    second = evaluate_random(items, IDS, seed=3, top_k=2, ks=(2,))
    assert first == second
    assert 0.0 <= first["recall@2"] <= 1.0
