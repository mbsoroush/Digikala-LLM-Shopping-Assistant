from digikala_assistant.retrieval.reviews import (
    ReviewIndex,
    chunks_from_rows,
    review_text,
    split_text,
)


def test_review_text_labels_pros_and_cons():
    text = review_text("عنوان", "متن", ["الف", "ب"], ["ج"])
    assert text == "عنوان\nمتن\nنکات مثبت: الف، ب\nنکات منفی: ج"


def test_review_text_skips_missing_parts():
    assert review_text(None, "متن", None, []) == "متن"
    assert review_text(None, None, None, None) == ""


def test_split_text_keeps_short_text_whole():
    assert split_text("  سلام  ", 100) == ["سلام"]
    assert split_text("", 100) == []


def test_split_text_overlaps_by_one_sentence():
    sentences = [f"جمله {i}." for i in range(30)]
    chunks = split_text(" ".join(sentences), 60)

    assert len(chunks) >= 3
    assert all(len(chunk) <= 60 for chunk in chunks)
    assert all(any(sentence in chunk for chunk in chunks) for sentence in sentences)
    for earlier, later in zip(chunks, chunks[1:], strict=False):
        last_sentence = " ".join(earlier.split(" ")[-2:])
        assert later.startswith(last_sentence)


def test_split_text_hard_wraps_long_tokens():
    assert split_text("x" * 25, 10) == ["x" * 10, "x" * 10, "x" * 5]


def test_chunks_from_rows_assigns_ids_and_parts():
    rows = [
        (5, 1, "t", "b", ["p"], None, 4.0, "recommended", 2),
        (6, 1, None, "x" * 1500, None, None, None, None, None),
    ]

    chunks = chunks_from_rows(rows)

    assert [chunk.chunk_id for chunk in chunks] == [500, 600, 601, 602]
    assert [chunk.part for chunk in chunks if chunk.comment_id == 6] == [0, 1, 2]
    assert chunks[0].likes == 2 and chunks[0].rating == 4.0
    assert chunks[1].likes == 0 and chunks[1].recommendation is None


def _index():
    rows = [
        (1, 1, None, "پوشک نشتی دارد", None, None, 3.0, "no_idea", 0),
        (2, 1, None, "کیفیت خوب", None, None, 5.0, "recommended", 1),
        (3, 2, None, "پوشک عالی بود نشتی نداره", None, None, 5.0, "recommended", 0),
    ]
    return ReviewIndex().fit_chunks(chunks_from_rows(rows))


def test_search_product_stays_inside_the_product():
    index = _index()

    first = index.search_product(1, "نشتی")
    second = index.search_product(2, "نشتی")

    assert [chunk.chunk_id for chunk, _ in first] == [100]
    assert [chunk.chunk_id for chunk, _ in second] == [300]
    assert first[0][1] > 0


def test_search_product_without_match_is_empty():
    index = _index()
    assert index.search_product(1, "عالی") == []
    assert index.search_product(999, "نشتی") == []
    assert index.search_product(1, "") == []


def test_top_reviews_orders_by_likes_then_length_and_skips_later_parts():
    rows = [
        (1, 1, None, "کوتاه", None, None, None, None, 5),
        (2, 1, None, "یک متن بلندتر از قبلی", None, None, None, None, 5),
        (3, 1, None, "نظر", None, None, None, None, 1),
        (4, 1, None, "x" * 1500, None, None, None, None, 0),
    ]
    index = ReviewIndex().fit_chunks(chunks_from_rows(rows))

    top = index.top_reviews(1, 10)

    assert [chunk.comment_id for chunk in top] == [2, 1, 3, 4]
    assert all(chunk.part == 0 for chunk in top)
    assert index.top_reviews(1, 2)[0].comment_id == 2


def test_frequent_terms_are_ignored_when_stop_df_is_set():
    words = ["الف", "ب", "ج", "د", "ه"]
    rows = [
        (number, 1, None, f"و خوب {word}", None, None, None, None, 0)
        for number, word in enumerate(words, start=1)
    ]
    chunks = chunks_from_rows(rows)
    plain = ReviewIndex().fit_chunks(chunks)
    filtered = ReviewIndex().fit_chunks(chunks, stop_df=0.5)

    assert plain.stop_terms == set()
    assert filtered.stop_terms == {"و", "خوب"}
    assert len(plain.search_product(1, "و خوب")) == 5
    assert filtered.search_product(1, "و خوب") == []
    hits = filtered.search_product(1, "و خوب الف")
    assert [chunk.chunk_id for chunk, _ in hits] == [100]


def test_min_coverage_rejects_chunks_that_match_only_common_terms():
    rows = [
        (1, 1, None, "نشت میکنه", None, None, None, None, 0),
        (2, 1, None, "خوب کار میکنه", None, None, None, None, 0),
        (3, 1, None, "عالی کار میکنه", None, None, None, None, 0),
        (4, 1, None, "سریع کار میکنه", None, None, None, None, 0),
        (5, 1, None, "ارزون", None, None, None, None, 0),
    ]
    index = ReviewIndex().fit_chunks(chunks_from_rows(rows))

    loose = index.search_product(1, "نشت میکنه", 10)
    strict = index.search_product(1, "نشت میکنه", 10, min_coverage=0.5)

    assert len(loose) == 4
    assert [chunk.comment_id for chunk, _ in strict] == [1]
    assert index.search_product(1, "نشت ناشناخته", 10, min_coverage=0.5) == []
    relaxed = index.search_product(1, "نشت ناشناخته", 10, min_coverage=0.3)
    assert [chunk.comment_id for chunk, _ in relaxed] == [1]
