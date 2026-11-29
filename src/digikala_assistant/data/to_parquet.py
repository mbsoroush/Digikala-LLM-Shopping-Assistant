"""Convert the raw CSVs to Parquet, keeping every column as text for now."""

from __future__ import annotations

from pathlib import Path

import duckdb
import typer

TABLES = {
    "products": "digikala-products.csv",
    "comments": "digikala-comments.csv",
}

app = typer.Typer(add_completion=False)


@app.command()
def main(
    raw_dir: Path = Path("data/raw"),
    out_dir: Path = Path("data/interim"),
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    for table, filename in TABLES.items():
        src = raw_dir / filename
        dst = out_dir / f"{table}.parquet"
        con.execute(
            f"""
            COPY (
                SELECT * FROM read_csv(
                    '{src}',
                    header = true,
                    all_varchar = true,
                    quote = '"',
                    escape = '"',
                    ignore_errors = true,
                    store_rejects = true,
                    rejects_table = 'rejects_{table}',
                    rejects_scan = 'rejects_scan_{table}'
                )
            ) TO '{dst}' (FORMAT parquet, COMPRESSION zstd)
            """
        )
        rows = con.execute(f"SELECT count(*) FROM read_parquet('{dst}')").fetchone()[0]
        rejected = con.execute(f"SELECT count(*) FROM rejects_{table}").fetchone()[0]
        typer.echo(f"{table}: {rows:,} rows written, {rejected:,} rejected -> {dst}")


if __name__ == "__main__":
    app()
