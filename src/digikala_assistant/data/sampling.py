"""Splits for the recommendation classifier and the review sample for the RAG index.

Everything is seeded and deterministic. Classifier splits are grouped by product
(stratified by vertical), texts that occur in validation or test are removed from
training, and repeated training texts are capped.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import duckdb
import pyarrow as pa
import typer

app = typer.Typer(add_completion=False)

LABELS = ("recommended", "not_recommended", "no_idea")
SEED = 42
VAL_FRAC = 0.1
TEST_FRAC = 0.1
TRAIN_CAP = 5
MIN_TEXT_CHARS = 3
INDEX_MIN_CHARS = 30
INDEX_MIN_REVIEWS = 5
INDEX_PRODUCTS_PER_VERTICAL = 3000
INDEX_MAX_PER_PRODUCT = 30
INDEX_MAX_BODY_COPIES = 20


def assign_product_splits(
    rows: list[tuple[int, str | None]], seed: int, val_frac: float, test_frac: float
) -> pa.Table:
    """Assign each product to train/val/test, stratified by vertical."""
    by_vertical: dict[str | None, list[int]] = {}
    for product_id, vertical in rows:
        by_vertical.setdefault(vertical, []).append(product_id)
    rng = random.Random(seed)
    ids: list[int] = []
    splits: list[str] = []
    for vertical in sorted(by_vertical, key=str):
        group = sorted(by_vertical[vertical])
        rng.shuffle(group)
        n_test = round(len(group) * test_frac)
        n_val = round(len(group) * val_frac)
        for i, product_id in enumerate(group):
            ids.append(product_id)
            if i < n_test:
                splits.append("test")
            elif i < n_test + n_val:
                splits.append("val")
            else:
                splits.append("train")
    return pa.table(
        {
            "product_id": pa.array(ids, pa.int64()),
            "split": pa.array(splits, pa.string()),
        }
    )


def build_classifier_splits(
    con: duckdb.DuckDBPyConnection,
    reviews: Path,
    products: Path,
    dst: Path,
    *,
    seed: int = SEED,
    val_frac: float = VAL_FRAC,
    test_frac: float = TEST_FRAC,
    train_cap: int = TRAIN_CAP,
    min_chars: int = MIN_TEXT_CHARS,
) -> dict[str, int]:
    labels = ", ".join(f"'{label}'" for label in LABELS)
    rows = con.execute(
        f"""
        SELECT DISTINCT product_id, p.vertical
        FROM read_parquet('{reviews}') r
        LEFT JOIN read_parquet('{products}') p USING (product_id)
        WHERE r.recommendation IN ({labels})
        """
    ).fetchall()
    con.register("product_split", assign_product_splits(rows, seed, val_frac, test_frac))
    con.execute(
        f"""
        COPY (
            WITH labeled AS (
                SELECT r.comment_id, r.product_id, r.recommendation AS label,
                       r.text_hash, s.split
                FROM read_parquet('{reviews}') r
                JOIN product_split s USING (product_id)
                WHERE r.recommendation IN ({labels}) AND r.evidence_chars >= {min_chars}
            ),
            eval_hashes AS (
                SELECT DISTINCT text_hash FROM labeled WHERE split <> 'train'
            ),
            ranked AS (
                SELECT l.*,
                    l.split <> 'train'
                        OR l.text_hash NOT IN (SELECT text_hash FROM eval_hashes)
                        AS clear_of_eval,
                    row_number() OVER (
                        PARTITION BY l.split, l.text_hash
                        ORDER BY md5(CAST(l.comment_id AS VARCHAR))
                    ) AS copy_rank
                FROM labeled l
            )
            SELECT comment_id, product_id, split, label, text_hash,
                   CASE WHEN split = 'train'
                        THEN clear_of_eval AND copy_rank <= {train_cap}
                        ELSE true END AS keep,
                   copy_rank = 1 AS unique_in_split
            FROM ranked
        ) TO '{dst}' (FORMAT parquet, COMPRESSION zstd)
        """
    )
    grouped = con.execute(
        f"""
        SELECT split, label, count(*), count(*) FILTER (WHERE keep),
               count(*) FILTER (WHERE unique_in_split)
        FROM read_parquet('{dst}') GROUP BY 1, 2 ORDER BY 1, 2
        """
    ).fetchall()
    stats: dict[str, int] = {}
    totals: dict[str, list[int]] = {}
    for split, label, total, kept, unique in grouped:
        stats[f"{split}_{label}_rows"] = total
        stats[f"{split}_{label}_kept"] = kept
        stats[f"{split}_{label}_unique_texts"] = unique
        entry = totals.setdefault(split, [0, 0])
        entry[0] += total
        entry[1] += kept
    for split, (total, kept) in totals.items():
        stats[f"{split}_rows"] = total
        stats[f"{split}_kept"] = kept
    return stats


def build_index_sample(
    con: duckdb.DuckDBPyConnection,
    reviews: Path,
    products: Path,
    dst: Path,
    *,
    seed: int = SEED,
    min_chars: int = INDEX_MIN_CHARS,
    min_reviews: int = INDEX_MIN_REVIEWS,
    products_per_vertical: int = INDEX_PRODUCTS_PER_VERTICAL,
    max_per_product: int = INDEX_MAX_PER_PRODUCT,
    max_body_copies: int = INDEX_MAX_BODY_COPIES,
    exclude_fake: bool = True,
) -> dict[str, int]:
    fake_filter = "AND NOT coalesce(p.is_fake, false)" if exclude_fake else ""
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE eligible AS
        SELECT r.* FROM read_parquet('{reviews}') r
        JOIN read_parquet('{products}') p USING (product_id)
        WHERE r.body_chars >= {min_chars}
          AND r.is_first_in_product
          AND r.body_copies <= {max_body_copies}
          {fake_filter}
        """
    )
    candidates = con.execute(
        f"""
        SELECT e.product_id, p.vertical
        FROM (
            SELECT product_id FROM eligible GROUP BY 1 HAVING count(*) >= {min_reviews}
        ) e
        JOIN read_parquet('{products}') p USING (product_id)
        """
    ).fetchall()
    by_vertical: dict[str | None, list[int]] = {}
    for product_id, vertical in candidates:
        by_vertical.setdefault(vertical, []).append(product_id)
    rng = random.Random(seed)
    chosen_ids: list[int] = []
    chosen_verticals: list[str | None] = []
    for vertical in sorted(by_vertical, key=str):
        group = sorted(by_vertical[vertical])
        rng.shuffle(group)
        for product_id in group[:products_per_vertical]:
            chosen_ids.append(product_id)
            chosen_verticals.append(vertical)
    con.register(
        "sampled_products",
        pa.table(
            {
                "product_id": pa.array(chosen_ids, pa.int64()),
                "vertical": pa.array(chosen_verticals, pa.string()),
            }
        ),
    )
    con.execute(
        f"""
        COPY (
            SELECT e.comment_id, e.product_id, s.vertical, e.title, e.body,
                   e.advantages, e.disadvantages, e.rating, e.recommendation,
                   e.is_buyer, e.likes, e.dislikes, e.jalali_year, e.jalali_month,
                   e.evidence_chars
            FROM eligible e
            JOIN sampled_products s USING (product_id)
            QUALIFY row_number() OVER (
                PARTITION BY e.product_id
                ORDER BY e.likes DESC NULLS LAST, e.evidence_chars DESC, e.comment_id
            ) <= {max_per_product}
        ) TO '{dst}' (FORMAT parquet, COMPRESSION zstd)
        """
    )
    total_reviews, total_products = con.execute(
        f"SELECT count(*), count(DISTINCT product_id) FROM read_parquet('{dst}')"
    ).fetchone()
    stats: dict[str, int] = {"reviews": total_reviews, "products": total_products}
    per_vertical = con.execute(
        f"""
        SELECT vertical, count(DISTINCT product_id), count(*)
        FROM read_parquet('{dst}') GROUP BY 1 ORDER BY 1
        """
    ).fetchall()
    for vertical, n_products, n_reviews in per_vertical:
        stats[f"products_{vertical}"] = n_products
        stats[f"reviews_{vertical}"] = n_reviews
    return stats


@app.command()
def main(
    reviews: Path = Path("data/processed/reviews.parquet"),
    products: Path = Path("data/processed/products.parquet"),
    out_dir: Path = Path("data/splits"),
    manifest: Path = Path("configs/split_manifest.json"),
    seed: int = SEED,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    Path("data/interim/duckdb_tmp").mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET temp_directory = 'data/interim/duckdb_tmp'")
    classifier = build_classifier_splits(
        con, reviews, products, out_dir / "classifier_rows.parquet", seed=seed
    )
    index = build_index_sample(con, reviews, products, out_dir / "index_sample.parquet", seed=seed)
    params = {
        "seed": seed,
        "val_frac": VAL_FRAC,
        "test_frac": TEST_FRAC,
        "train_cap": TRAIN_CAP,
        "min_text_chars": MIN_TEXT_CHARS,
        "index_min_chars": INDEX_MIN_CHARS,
        "index_min_reviews": INDEX_MIN_REVIEWS,
        "index_products_per_vertical": INDEX_PRODUCTS_PER_VERTICAL,
        "index_max_per_product": INDEX_MAX_PER_PRODUCT,
        "index_max_body_copies": INDEX_MAX_BODY_COPIES,
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps(
            {"params": params, "classifier": classifier, "index_sample": index},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    typer.echo("classifier")
    for key, value in classifier.items():
        typer.echo(f"  {key}: {value:,}")
    typer.echo("index_sample")
    for key, value in index.items():
        typer.echo(f"  {key}: {value:,}")


if __name__ == "__main__":
    app()
