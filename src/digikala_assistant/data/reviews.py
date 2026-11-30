"""Build the review-level table used by the classifier and the RAG index.

Adds parsed pros/cons (placeholders such as "none" removed), content-length
features, and duplicate counts. Nothing is filtered here: later stages decide
what to keep, so every decision stays visible and reversible.

The pros/cons statistics count distinct raw strings, not review rows.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from pathlib import Path

import duckdb
import pyarrow as pa
import typer

app = typer.Typer(add_completion=False)

_NONE = re.compile(
    r"^(فعلا |تا الان |تا حالا |هنوز )?(مشکلی |موردی )?"
    r"(ندارد|نداره|ندیدم|نداشت|هیچی|هیچ|هیچکدام|ندارم)( بود)?$"
)
_PRAISE = {"عالی", "خوب", "عالیه", "خوبه", "عالی بود", "خوب بود"}
_WORD = re.compile(r"\w")


def parse_points(raw: str, kind: str, stats: Counter) -> list[str] | None:
    """Parse a serialized pros/cons list; return cleaned items or None."""
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        stats["parse_error"] += 1
        return None
    if isinstance(value, dict):
        items = list(value.values())
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        stats["unexpected_type"] += 1
        return None
    out: list[str] = []
    for item in items:
        text = " ".join(str(item).split())
        if not _WORD.search(text):
            stats["dropped_empty"] += 1
        elif _NONE.match(text):
            stats["dropped_placeholder"] += 1
        elif kind == "cons" and text in _PRAISE:
            stats["dropped_praise_in_cons"] += 1
        elif text in out:
            stats["dropped_duplicate_item"] += 1
        else:
            out.append(text)
    if not out:
        stats["empty_after_cleaning"] += 1
        return None
    return out


def _point_map(
    con: duckdb.DuckDBPyConnection, src: Path, column: str, kind: str, stats: Counter
) -> pa.Table:
    raws = [
        row[0]
        for row in con.execute(
            f"SELECT DISTINCT {column} FROM read_parquet('{src}') WHERE {column} IS NOT NULL"
        ).fetchall()
    ]
    parsed = [parse_points(raw, kind, stats) for raw in raws]
    return pa.table(
        {
            "raw": pa.array(raws, pa.string()),
            "items": pa.array(parsed, pa.list_(pa.string())),
        }
    )


def build_reviews(con: duckdb.DuckDBPyConnection, src: Path, dst: Path) -> dict[str, int]:
    pros_stats: Counter = Counter()
    cons_stats: Counter = Counter()
    con.register("pros_map", _point_map(con, src, "advantages_raw", "pros", pros_stats))
    con.register("cons_map", _point_map(con, src, "disadvantages_raw", "cons", cons_stats))
    con.execute(
        f"""
        COPY (
            WITH base AS (
                SELECT c.* EXCLUDE (advantages_raw, disadvantages_raw),
                       p.items AS advantages,
                       d.items AS disadvantages
                FROM read_parquet('{src}') c
                LEFT JOIN pros_map p ON p.raw = c.advantages_raw
                LEFT JOIN cons_map d ON d.raw = c.disadvantages_raw
            ),
            feat AS (
                SELECT *,
                    length(body) AS body_chars,
                    coalesce(length(title), 0) + coalesce(length(body), 0)
                        + coalesce(length(array_to_string(advantages, ' ')), 0)
                        + coalesce(length(array_to_string(disadvantages, ' ')), 0)
                        AS evidence_chars,
                    CASE WHEN body IS NULL THEN NULL ELSE hash(body) END AS body_hash,
                    hash(concat_ws(chr(31), title, body,
                                   array_to_string(advantages, chr(30)),
                                   array_to_string(disadvantages, chr(30)))) AS text_hash
                FROM base
            )
            SELECT *,
                CASE WHEN body_hash IS NULL THEN NULL
                     ELSE count(*) OVER (PARTITION BY body_hash) END AS body_copies,
                count(*) OVER (PARTITION BY text_hash) AS text_copies,
                count(*) OVER (PARTITION BY product_id, text_hash) AS text_copies_in_product,
                row_number() OVER (
                    PARTITION BY product_id, text_hash
                    ORDER BY likes DESC NULLS LAST, comment_id
                ) = 1 AS is_first_in_product
            FROM feat
        ) TO '{dst}' (FORMAT parquet, COMPRESSION zstd)
        """
    )
    rows, with_pros, with_cons, generic, dup_rows, extra = con.execute(
        f"""
        SELECT count(*),
               count(*) FILTER (WHERE advantages IS NOT NULL),
               count(*) FILTER (WHERE disadvantages IS NOT NULL),
               count(*) FILTER (WHERE body_copies >= 50),
               count(*) FILTER (WHERE text_copies >= 2),
               count(*) FILTER (WHERE NOT is_first_in_product)
        FROM read_parquet('{dst}')
        """
    ).fetchone()
    stats: dict[str, int] = {
        "rows": rows,
        "with_advantages": with_pros,
        "with_disadvantages": with_cons,
        "rows_body_copies_ge_50": generic,
        "rows_text_copies_ge_2": dup_rows,
        "rows_extra_copy_in_product": extra,
    }
    for prefix, counter in (("pros", pros_stats), ("cons", cons_stats)):
        for key, value in sorted(counter.items()):
            stats[f"{prefix}_{key}"] = value
    return stats


@app.command()
def main(
    src: Path = Path("data/processed/comments.parquet"),
    dst: Path = Path("data/processed/reviews.parquet"),
) -> None:
    Path("data/interim/duckdb_tmp").mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET temp_directory = 'data/interim/duckdb_tmp'")
    for key, value in build_reviews(con, src, dst).items():
        typer.echo(f"  {key}: {value:,}")


if __name__ == "__main__":
    app()
