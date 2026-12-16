from digikala_assistant.evaluation.candidates import ProductStats
from digikala_assistant.evaluation.extraction import ExtractedFilters
from digikala_assistant.search.product_search import ProductSearcher


class FakeCategories:
    def __init__(self, names):
        self.names = set(names)

    def rank(self, phrase, top_k=3):
        return [phrase] if phrase in self.names else []


def _stat(pid, category, pct, labeled, rec):
    return ProductStats(pid, "v", category, None, 100, pct, labeled, rec, labeled - rec)


STATS = [
    _stat(1, "A", 0.1, 30, 27),
    _stat(2, "A", 0.5, 30, 27),
    _stat(3, "A", 0.1, 30, 15),
    _stat(4, "A", 0.1, 5, 5),
    _stat(20, "B", 0.1, 30, 15),
    _stat(30, "C", 0.1, 5, 5),
    _stat(40, "E", 0.9, 30, 15),
    _stat(5, "D", 0.9, 30, 27),
    _stat(6, "D", 0.9, 30, 27),
]
DOCS = {5: "قلم قرمز", 6: "قلم آبی"}


def _searcher(category, cheap=False, satisfaction="normal"):
    def extract(_query):
        if category is None:
            return None
        return ExtractedFilters(category=category, cheap=cheap, satisfaction=satisfaction)

    ids = [s.product_id for s in STATS]
    docs = [DOCS.get(pid, f"محصول {pid}") for pid in ids]
    return ProductSearcher(STATS, ids, docs, extract, FakeCategories("ABCDE"))


def test_filters_keep_only_cheap_well_rated_products_with_enough_reviews():
    result = _searcher("A", cheap=True).search("قلم")
    assert (result.status, result.product_ids, result.n_matches) == ("ok", (1,), 1)


def test_satisfaction_is_relaxed_before_price():
    result = _searcher("B", cheap=True).search("قلم")
    assert result.status == "relaxed"
    assert (result.dropped, result.product_ids) == (("satisfaction",), (20,))
    both = _searcher("E", cheap=True).search("قلم")
    assert both.dropped == ("satisfaction", "cheap") and both.product_ids == (40,)


def test_category_is_never_relaxed():
    result = _searcher("C", cheap=True).search("قلم")
    assert (result.status, result.product_ids) == ("no_match", ())


def test_empty_category_is_out_of_scope_and_failed_extraction_is_reported():
    assert _searcher("").search("قلم").status == "out_of_scope"
    assert _searcher(None).search("قلم").status == "extraction_failed"


def test_matches_are_ranked_by_text_match_and_k_limits_the_list():
    searcher = _searcher("D")
    assert searcher.search("قلم قرمز").product_ids == (5, 6)
    assert searcher.search("قلم آبی", k=1).product_ids == (6,)
    assert searcher.search("قلم آبی", k=None).n_matches == 2
