"""Clean the interim Parquet tables into analysis-ready tables.

Each rule is a decision from the data audit. The run reports how many rows each
step removes, so the effect of every decision stays visible.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import typer

app = typer.Typer(add_completion=False)

_ARABIC_TO_PERSIAN = {"\u064a": "\u06cc", "\u0643": "\u06a9"}
_FROM = (
    "".join(_ARABIC_TO_PERSIAN)
    + "".join(chr(0x0660 + i) for i in range(10))
    + "".join(chr(0x06F0 + i) for i in range(10))
)
_TO = "".join(_ARABIC_TO_PERSIAN.values()) + "0123456789" * 2
_TABLE = str.maketrans(_FROM, _TO)

JALALI_MONTHS = (
    "فروردین",
    "اردیبهشت",
    "خرداد",
    "تیر",
    "مرداد",
    "شهریور",
    "مهر",
    "آبان",
    "آذر",
    "دی",
    "بهمن",
    "اسفند",
)


def _norm(col: str) -> str:
    return f"translate({col}, '{_FROM}', '{_TO}')"


def _null(col: str) -> str:
    return f"NULLIF(NULLIF(trim({col}), ''), 'nan')"


def _text(col: str) -> str:
    no_cr = f"replace(replace({col}, chr(13), ''), chr(160), ' ')"
    collapsed = f"regexp_replace({_norm(no_cr)}, '[ \\t]+', ' ', 'g')"
    stripped = f"regexp_replace({collapsed}, '^\\s+|\\s+$', '', 'g')"
    return f"NULLIF(NULLIF({stripped}, ''), 'nan')"


def _int(col: str) -> str:
    return f"try_cast(try_cast({col} AS DOUBLE) AS BIGINT)"


def _count(con: duckdb.DuckDBPyConnection, table: str) -> int:
    return con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def clean_comments(con: duckdb.DuckDBPyConnection, src: Path, dst: Path) -> dict[str, int]:
    stats = {"rows_in": con.execute(f"SELECT count(*) FROM read_parquet('{src}')").fetchone()[0]}
    con.execute(f"CREATE OR REPLACE TEMP TABLE c1 AS SELECT DISTINCT * FROM read_parquet('{src}')")
    stats["after_exact_dedup"] = _count(con, "c1")
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE c2 AS
        SELECT * FROM c1
        QUALIFY row_number() OVER (
            PARTITION BY id
            ORDER BY try_cast(likes AS INTEGER) DESC NULLS LAST, length(body) DESC
        ) = 1
        """
    )
    stats["after_id_dedup"] = _count(con, "c2")

    month_case = (
        "CASE split_part(date_n, ' ', 2) "
        + " ".join(
            f"WHEN '{name.translate(_TABLE)}' THEN {i}" for i, name in enumerate(JALALI_MONTHS, 1)
        )
        + " END"
    )
    con.execute(
        f"""
        COPY (
            SELECT
                CAST(id AS BIGINT) AS comment_id,
                CAST(product_id AS BIGINT) AS product_id,
                {_text("title")} AS title,
                {_text("body")} AS body,
                NULLIF(try_cast(rate AS DOUBLE), 0.0) AS rating,
                {_null("recommendation_status")} AS recommendation,
                lower(trim(is_buyer)) = 'true' AS is_buyer,
                {_text("advantages")} AS advantages_raw,
                {_text("disadvantages")} AS disadvantages_raw,
                try_cast(likes AS INTEGER) AS likes,
                try_cast(dislikes AS INTEGER) AS dislikes,
                {_text("seller_title")} AS seller_title,
                {_null("seller_code")} AS seller_code,
                {_null("true_to_size_rate")} AS size_fit,
                try_cast(split_part(date_n, ' ', 3) AS INTEGER) AS jalali_year,
                {month_case} AS jalali_month,
                try_cast(split_part(date_n, ' ', 1) AS INTEGER) AS jalali_day
            FROM (SELECT *, trim({_norm("created_at")}) AS date_n FROM c2)
        ) TO '{dst}' (FORMAT parquet, COMPRESSION zstd)
        """
    )
    rows, no_rating, no_label, no_date = con.execute(
        f"""
        SELECT count(*),
               count(*) FILTER (WHERE rating IS NULL),
               count(*) FILTER (WHERE recommendation IS NULL),
               count(*) FILTER (WHERE jalali_year IS NULL OR jalali_month IS NULL)
        FROM read_parquet('{dst}')
        """
    ).fetchone()
    stats.update(
        rows_out=rows, rating_missing=no_rating, label_missing=no_label, date_unparsed=no_date
    )
    return stats


def clean_products(con: duckdb.DuckDBPyConnection, src: Path, out_dir: Path) -> dict[str, int]:
    stats = {"rows_in": con.execute(f"SELECT count(*) FROM read_parquet('{src}')").fetchone()[0]}
    con.execute(f"CREATE OR REPLACE TEMP TABLE p1 AS SELECT DISTINCT * FROM read_parquet('{src}')")
    stats["after_exact_dedup"] = _count(con, "p1")
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE p2 AS
        SELECT
            CAST(id AS BIGINT) AS product_id,
            {_text("title_fa")} AS title,
            NULLIF({_int("Rate")}, 0) AS rating_pct,
            NULLIF({_int("Rate_cnt")}, 0) AS rating_count,
            {_text("Category1")} AS category1,
            {_text("Category2")} AS category2,
            {_text("Brand")} AS brand,
            NULLIF({_int("Price")}, 0) AS price_rial,
            {_text("Seller")} AS seller,
            lower(trim(Is_Fake)) = 'true' AS is_fake,
            NULLIF({_int("min_price_last_month")}, 0) AS min_price_last_month_rial,
            {_null("sub_category")} AS vertical
        FROM p1
        """
    )
    offers = out_dir / "offers.parquet"
    products = out_dir / "products.parquet"
    con.execute(f"COPY p2 TO '{offers}' (FORMAT parquet, COMPRESSION zstd)")
    con.execute(
        f"""
        COPY (
            SELECT * FROM p2
            QUALIFY row_number() OVER (
                PARTITION BY product_id
                ORDER BY (price_rial IS NOT NULL) DESC,
                         rating_count DESC NULLS LAST,
                         price_rial ASC NULLS LAST,
                         seller
            ) = 1
        ) TO '{products}' (FORMAT parquet, COMPRESSION zstd)
        """
    )
    rows, no_price, unrated, fake = con.execute(
        f"""
        SELECT count(*),
               count(*) FILTER (WHERE price_rial IS NULL),
               count(*) FILTER (WHERE rating_pct IS NULL),
               count(*) FILTER (WHERE is_fake)
        FROM read_parquet('{products}')
        """
    ).fetchone()
    stats.update(
        offers_rows=stats["after_exact_dedup"],
        products_rows=rows,
        price_missing=no_price,
        unrated=unrated,
        flagged_fake=fake,
    )
    return stats


@app.command()
def main(
    interim_dir: Path = Path("data/interim"),
    out_dir: Path = Path("data/processed"),
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    typer.echo("products")
    for key, value in clean_products(con, interim_dir / "products.parquet", out_dir).items():
        typer.echo(f"  {key}: {value:,}")
    typer.echo("comments")
    for key, value in clean_comments(
        con, interim_dir / "comments.parquet", out_dir / "comments.parquet"
    ).items():
        typer.echo(f"  {key}: {value:,}")


if __name__ == "__main__":
    app()
