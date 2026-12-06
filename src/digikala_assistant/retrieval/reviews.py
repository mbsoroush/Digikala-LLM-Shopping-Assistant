"""Review chunking and per-product lexical retrieval (v0).

A review is the natural retrieval unit: it is short, self-contained, and carries its own
metadata. Reviews longer than MAX_CHARS are split on sentence boundaries with one
sentence of overlap, so a long review never dominates a prompt. Retrieval is BM25 with
statistics from the whole index, restricted to one product's chunks.
"""

from __future__ import annotations

import math
import re
import textwrap
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import duckdb
import typer

from digikala_assistant.retrieval.bm25 import BM25Index
from digikala_assistant.retrieval.text import tokenize

app = typer.Typer(add_completion=False)

MAX_CHARS = 700
STOP_DF: float | None = None
FIELDS = (
    "comment_id, product_id, title, body, advantages, disadvantages, rating, recommendation, likes"
)
_SENTENCE_END = re.compile(r"(?<=[.!?؟…])\s+|\n+")


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    comment_id: int
    product_id: int
    part: int
    text: str
    rating: float | None
    recommendation: str | None
    likes: int


def review_text(
    title: str | None,
    body: str | None,
    pros: Sequence[str] | None,
    cons: Sequence[str] | None,
) -> str:
    parts = []
    if title:
        parts.append(title)
    if body:
        parts.append(body)
    if pros:
        parts.append("نکات مثبت: " + "، ".join(pros))
    if cons:
        parts.append("نکات منفی: " + "، ".join(cons))
    return "\n".join(parts)


def _hard_wrap(text: str, max_chars: int) -> list[str]:
    return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]


def split_text(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Split on sentence boundaries into chunks of at most max_chars, one-sentence overlap."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    pieces = [
        wrapped
        for sentence in _SENTENCE_END.split(text)
        if sentence.strip()
        for wrapped in _hard_wrap(sentence.strip(), max_chars)
    ]
    chunks: list[str] = []
    current: list[str] = []
    for piece in pieces:
        if current and len(" ".join([*current, piece])) > max_chars:
            chunks.append(" ".join(current))
            tail = current[-1]
            current = [tail] if len(tail) + 1 + len(piece) <= max_chars else []
        current.append(piece)
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunks_from_rows(rows: Iterable[Sequence], max_chars: int = MAX_CHARS) -> list[Chunk]:
    chunks: list[Chunk] = []
    for comment_id, product_id, title, body, pros, cons, rating, recommendation, likes in rows:
        text = review_text(title, body, pros, cons)
        for part, piece in enumerate(split_text(text, max_chars)):
            if part >= 100:
                raise ValueError(f"review {comment_id} has too many chunks")
            chunks.append(
                Chunk(
                    chunk_id=comment_id * 100 + part,
                    comment_id=comment_id,
                    product_id=product_id,
                    part=part,
                    text=piece,
                    rating=rating,
                    recommendation=recommendation,
                    likes=int(likes or 0),
                )
            )
    return chunks


class ReviewIndex(BM25Index):
    """BM25 over review chunks with per-product search."""

    def fit_chunks(self, chunks: Sequence[Chunk], stop_df: float | None = None) -> ReviewIndex:
        self.chunks = {chunk.chunk_id: chunk for chunk in chunks}
        self.by_product: dict[int, list[int]] = defaultdict(list)
        for chunk in chunks:
            self.by_product[chunk.product_id].append(chunk.chunk_id)
        self.fit([c.chunk_id for c in chunks], [tokenize(c.text) for c in chunks])
        self._position = {chunk_id: i for i, chunk_id in enumerate(self._ids)}
        self._max_idf = math.log(1.0 + (len(self._ids) + 0.5) / 0.5)
        self.stop_terms: set[str] = set()
        if stop_df is not None:
            limit = stop_df * len(self._ids)
            self.stop_terms = {
                term for term, entries in self._postings.items() if len(entries) > limit
            }
        return self

    def search_product(
        self,
        product_id: int,
        query: str,
        top_k: int = 5,
        min_coverage: float = 0.0,
    ) -> list[tuple[Chunk, float]]:
        """BM25 within one product. A chunk must match at least min_coverage of the query's
        total IDF weight; terms missing from the index count at maximum weight."""
        allowed = {self._position[cid] for cid in self.by_product.get(product_id, ())}
        terms = set(tokenize(query)) - self.stop_terms
        total_weight = sum(self._idf.get(term, self._max_idf) for term in terms)
        scores: dict[int, float] = defaultdict(float)
        matched: dict[int, float] = defaultdict(float)
        for term in terms:
            entries = self._postings.get(term)
            if entries is None:
                continue
            idf = self._idf[term]
            for position, count in entries:
                if position not in allowed:
                    continue
                length_norm = 1.0 - self.b + self.b * self._lengths[position] / self._avgdl
                scores[position] += idf * count * (self.k1 + 1.0) / (count + self.k1 * length_norm)
                matched[position] += idf
        kept = [
            (position, score)
            for position, score in scores.items()
            if total_weight > 0 and matched[position] / total_weight >= min_coverage
        ]
        ranked = sorted(kept, key=lambda item: (-item[1], item[0]))[:top_k]
        return [(self.chunks[self._ids[position]], score) for position, score in ranked]

    def top_reviews(self, product_id: int, top_k: int = 5) -> list[Chunk]:
        """Most-liked, then longest, first chunk of each review: for broad questions."""
        firsts = [
            self.chunks[chunk_id]
            for chunk_id in self.by_product.get(product_id, ())
            if self.chunks[chunk_id].part == 0
        ]
        firsts.sort(key=lambda c: (-c.likes, -len(c.text), c.chunk_id))
        return firsts[:top_k]


def build_index(
    con: duckdb.DuckDBPyConnection, index_sample: Path, max_chars: int = MAX_CHARS
) -> ReviewIndex:
    rows = con.execute(f"SELECT {FIELDS} FROM read_parquet('{index_sample}')").fetchall()
    chunks = chunks_from_rows(rows, max_chars)
    return ReviewIndex().fit_chunks(chunks, stop_df=STOP_DF)


def popular_products(
    con: duckdb.DuckDBPyConnection, index_sample: Path, products: Path, n: int = 10
) -> list[tuple[int, str, int]]:
    return con.execute(
        f"""
        SELECT s.product_id, p.title, count(*) AS n
        FROM read_parquet('{index_sample}') s
        JOIN read_parquet('{products}') p USING (product_id)
        GROUP BY 1, 2
        ORDER BY n DESC, 1
        LIMIT {int(n)}
        """
    ).fetchall()


@app.command()
def main(
    product_id: int = 0,
    query: str = "",
    top_k: int = 5,
    index_sample: Path = Path("data/splits/index_sample.parquet"),
    products: Path = Path("data/processed/products.parquet"),
) -> None:
    con = duckdb.connect()
    if not product_id:
        for pid, title, count in popular_products(con, index_sample, products):
            typer.echo(f"{pid} | reviews={count} | {title}")
        typer.echo("rerun with --product-id <id> --query <text>")
        return
    index = build_index(con, index_sample)
    typer.echo(f"index: {len(index):,} chunks")
    if query:
        results = index.search_product(product_id, query, top_k)
    else:
        results = [(chunk, 0.0) for chunk in index.top_reviews(product_id, top_k)]
    if not results:
        typer.echo("no matching reviews")
    for chunk, score in results:
        typer.echo(
            f"[{chunk.comment_id}] score={score:.2f} rating={chunk.rating} "
            f"rec={chunk.recommendation} likes={chunk.likes}"
        )
        typer.echo(textwrap.shorten(chunk.text.replace("\n", " | "), width=300))


if __name__ == "__main__":
    app()
