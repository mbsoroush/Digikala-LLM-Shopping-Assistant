import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from digikala_assistant.evaluation.review_qa import (
    ProductPick,
    format_product_block,
    load_reviews,
    round_robin,
    select_products,
)


def _write_index(path, entries):
    pq.write_table(
        pa.table(
            {
                "comment_id": pa.array([e[0] for e in entries], pa.int64()),
                "product_id": pa.array([e[1] for e in entries], pa.int64()),
                "vertical": pa.array([e[2] for e in entries], pa.string()),
                "title": pa.array([e[3] for e in entries], pa.string()),
                "body": pa.array([e[4] for e in entries], pa.string()),
                "advantages": pa.array([e[5] for e in entries], pa.list_(pa.string())),
                "disadvantages": pa.array([e[6] for e in entries], pa.list_(pa.string())),
            }
        ),
        path,
    )


def _write_products(path, entries):
    pq.write_table(
        pa.table(
            {
                "product_id": pa.array([e[0] for e in entries], pa.int64()),
                "category2": pa.array([e[1] for e in entries], pa.string()),
                "title": pa.array([e[2] for e in entries], pa.string()),
            }
        ),
        path,
    )


def _catalog(tmp_path):
    layout = [
        (1, "v1", 25),
        (2, "v1", 25),
        (3, "v1", 25),
        (4, "v2", 25),
        (5, "v2", 25),
        (6, "v2", 5),
    ]
    entries = [
        (pid * 1000 + i, pid, vertical, None, f"متن {i}", None, None)
        for pid, vertical, count in layout
        for i in range(count)
    ]
    index_path, products_path = tmp_path / "index.parquet", tmp_path / "products.parquet"
    _write_index(index_path, entries)
    _write_products(
        products_path,
        [
            (1, "a", "t1"),
            (2, "a", "t2"),
            (3, "b", "t3"),
            (4, "c", "t4"),
            (5, "d", "t5"),
            (6, "e", "t6"),
        ],
    )
    return index_path, products_path


def test_select_products_is_deterministic_stratified_and_distinct(tmp_path):
    index_path, products_path = _catalog(tmp_path)
    con = duckdb.connect()

    picks = select_products(con, index_path, products_path, per_vertical=2, min_reviews=20, seed=1)
    again = select_products(con, index_path, products_path, per_vertical=2, min_reviews=20, seed=1)

    assert picks == again
    assert [pick.vertical for pick in picks] == ["v1", "v2", "v1", "v2"]
    assert 6 not in {pick.product_id for pick in picks}
    assert {pick.category2 for pick in picks if pick.vertical == "v1"} == {"a", "b"}
    assert {pick.category2 for pick in picks if pick.vertical == "v2"} == {"c", "d"}


def test_select_products_respects_min_reviews(tmp_path):
    index_path, products_path = _catalog(tmp_path)
    picks = select_products(duckdb.connect(), index_path, products_path, min_reviews=30)
    assert picks == []


def test_round_robin_interleaves_verticals():
    def pick(pid, vertical):
        return ProductPick(pid, vertical, "c", "t", 20)

    chosen = {"a": [pick(1, "a"), pick(2, "a"), pick(3, "a")], "b": [pick(4, "b")]}
    assert [item.product_id for item in round_robin(chosen)] == [1, 4, 2, 3]
    assert round_robin({}) == []


def test_format_product_block_numbers_reviews():
    pick = ProductPick(7, "v1", "a", "عنوان", 2)
    text, mapping = format_product_block("B1P1", pick, [(11, "الف"), (22, "ب")])

    assert text == "### B1P1 | v1 | a | عنوان\n[1] الف\n[2] ب"
    assert mapping == {1: 11, 2: 22}


def test_load_reviews_orders_by_id_joins_fields_and_truncates(tmp_path):
    index_path = tmp_path / "index.parquet"
    _write_index(
        index_path,
        [
            (30, 1, "v1", "عنوان", "متن سی", ["خوب"], ["بد"]),
            (10, 1, "v1", None, "x" * 400, None, None),
            (20, 1, "v1", None, "متن بیست", None, None),
            (99, 2, "v1", None, "محصول دیگر", None, None),
        ],
    )

    assert len(load_reviews(duckdb.connect(), index_path, 1)[0][1]) == 400
    reviews = load_reviews(duckdb.connect(), index_path, 1, max_chars=300)

    assert [comment_id for comment_id, _ in reviews] == [10, 20, 30]
    assert len(reviews[0][1]) == 300 and reviews[0][1].endswith("…")
    assert reviews[2][1] == "عنوان | متن سی | نکات مثبت: خوب | نکات منفی: بد"
