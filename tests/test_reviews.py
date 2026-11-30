from collections import Counter

import duckdb

from digikala_assistant.data.reviews import build_reviews, parse_points


def test_parse_points_cleans_lists_and_dicts():
    assert parse_points("['قیمت مناسب', 'ندارد ', 'قیمت مناسب']", "pros", Counter()) == [
        "قیمت مناسب"
    ]
    assert parse_points("{'0': 'پاک کنندگی', '2': 'مخصوص موی چرب'}", "pros", Counter()) == [
        "پاک کنندگی",
        "مخصوص موی چرب",
    ]
    assert parse_points("['قیمت بالا']", "cons", Counter()) == ["قیمت بالا"]


def test_parse_points_drops_placeholders_and_praise_in_cons():
    assert parse_points("['ندارد']", "cons", Counter()) is None
    assert parse_points("['فعلا ندیدم']", "cons", Counter()) is None
    assert parse_points("['عالی']", "cons", Counter()) is None
    assert parse_points("['عالی']", "pros", Counter()) == ["عالی"]


def test_parse_points_counts_errors():
    stats = Counter()
    assert parse_points("not a list [", "pros", stats) is None
    assert stats["parse_error"] == 1


def test_build_reviews(tmp_path):
    con = duckdb.connect()
    src, dst = tmp_path / "c.parquet", tmp_path / "r.parquet"
    con.execute(
        f"""
        COPY (SELECT * FROM (VALUES
            (1, 10, 'T', 'عالی', 'recommended', '[''قیمت مناسب'']', '[''ندارد'']', 1),
            (2, 10, 'T', 'عالی', 'recommended', '[''قیمت مناسب'']', '[''ندارد'']', 3),
            (3, 11, NULL, 'عالی', NULL, NULL, NULL, 0)
        ) t(comment_id, product_id, title, body, recommendation,
            advantages_raw, disadvantages_raw, likes)) TO '{src}' (FORMAT parquet)
        """
    )

    stats = build_reviews(con, src, dst)

    assert stats["rows"] == 3
    rows = {
        r[0]: r
        for r in con.execute(
            f"""SELECT comment_id, advantages, disadvantages, body_copies, text_copies,
                       text_copies_in_product, is_first_in_product
                FROM read_parquet('{dst}')"""
        ).fetchall()
    }
    assert rows[1][1] == ["قیمت مناسب"] and rows[1][2] is None
    assert (rows[1][3], rows[1][4], rows[1][5]) == (3, 2, 2)
    assert rows[3][4] == 1
    assert rows[2][6] is True and rows[1][6] is False
