import duckdb

from digikala_assistant.data.clean import clean_comments, clean_products

COMMENT_COLS = (
    "id",
    "title",
    "body",
    "created_at",
    "rate",
    "recommendation_status",
    "is_buyer",
    "product_id",
    "advantages",
    "disadvantages",
    "likes",
    "dislikes",
    "seller_title",
    "seller_code",
    "true_to_size_rate",
)
PRODUCT_COLS = (
    "id",
    "title_fa",
    "Rate",
    "Rate_cnt",
    "Category1",
    "Category2",
    "Brand",
    "Price",
    "Seller",
    "Is_Fake",
    "min_price_last_month",
    "sub_category",
)


def _write(con, path, cols, rows):
    values = ", ".join(
        "(" + ", ".join("'" + v.replace("'", "''") + "'" for v in row) + ")" for row in rows
    )
    con.execute(
        f"COPY (SELECT * FROM (VALUES {values}) t({', '.join(cols)})) TO '{path}' (FORMAT parquet)"
    )


def _comment(cid, body="good", likes="0", rate="5.0", status="recommended"):
    return (
        cid,
        "nan",
        body,
        "13 \u0645\u0631\u062f\u0627\u062f 1396",
        rate,
        status,
        "True",
        "10",
        "nan",
        "nan",
        likes,
        "0",
        "shop",
        "AB1",
        "nan",
    )


def test_clean_comments(tmp_path):
    con = duckdb.connect()
    src, dst = tmp_path / "c.parquet", tmp_path / "out.parquet"
    rows = [
        _comment("1", likes="1"),
        _comment("1", likes="5"),
        _comment("2", body="\u064a\u0643 \u06f1\u06f2", rate="0.0", status="nan"),
        _comment("3", rate="4.5"),
        _comment("3", rate="4.5"),
    ]
    _write(con, src, COMMENT_COLS, rows)

    stats = clean_comments(con, src, dst)

    assert (stats["rows_in"], stats["after_exact_dedup"], stats["after_id_dedup"]) == (5, 4, 3)
    out = {
        r[0]: r
        for r in con.execute(
            f"""SELECT comment_id, likes, body, rating, recommendation,
                       jalali_year, jalali_month, jalali_day
                FROM read_parquet('{dst}')"""
        ).fetchall()
    }
    assert out[1][1] == 5
    assert out[2][2] == "\u06cc\u06a9 12"
    assert out[2][3] is None and out[2][4] is None
    assert out[3][3] == 4.5
    assert out[1][5:] == (1396, 5, 13)


def test_clean_products(tmp_path):
    con = duckdb.connect()
    src = tmp_path / "p.parquet"
    first = ("1", "puzzle", "0", "0", "toys", "nan", "misc", "250000", "A", "False", "0", "toys")
    second = (
        "1",
        "puzzle",
        "0",
        "0",
        "toys",
        "nan",
        "misc",
        "340000",
        "B",
        "False",
        "230000",
        "toys",
    )
    other = ("2", "book", "80", "12", "books", "pens", "brand", "0", "C", "True", "0", "books")
    _write(con, src, PRODUCT_COLS, [first, second, first, other])

    stats = clean_products(con, src, tmp_path)

    assert (stats["rows_in"], stats["after_exact_dedup"], stats["products_rows"]) == (4, 3, 2)
    out = {
        r[0]: r
        for r in con.execute(
            f"""SELECT product_id, price_rial, rating_pct, category2, is_fake
                FROM read_parquet('{tmp_path / "products.parquet"}')"""
        ).fetchall()
    }
    assert out[1][1] == 250000 and out[1][2] is None and out[1][3] is None
    assert out[2][1] is None and out[2][2] == 80 and out[2][4] is True
