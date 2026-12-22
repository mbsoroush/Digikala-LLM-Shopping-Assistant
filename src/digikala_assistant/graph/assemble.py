"""Assemble the real agent: the models, indexes and data behind the graph's tools."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb

from digikala_assistant.analytics.categories import CategoryAnalytics
from digikala_assistant.analytics.extract import build_analytics_client, make_extractor
from digikala_assistant.analytics.flow import AnalyticsFlow
from digikala_assistant.evaluation.candidates import load_stats
from digikala_assistant.evaluation.extraction import CategoryIndex
from digikala_assistant.evaluation.extraction_llm import (
    ExactFirstIndex,
    build_client,
    make_predictor,
)
from digikala_assistant.evaluation.search_baseline import load_product_corpus
from digikala_assistant.generation.aspect import build_aspect_client, make_aspect_rewriter
from digikala_assistant.generation.compare import compare_by_aspect
from digikala_assistant.generation.grounded import build_generation_client, load_prompt
from digikala_assistant.generation.qa import answer_review_question
from digikala_assistant.graph.agent import AgentState, AgentTools, build_graph
from digikala_assistant.graph.router import build_router_client, make_classifier
from digikala_assistant.llm.ledger import Ledger
from digikala_assistant.retrieval.dense import build_embedder
from digikala_assistant.retrieval.hybrid import HybridReviewRetriever
from digikala_assistant.retrieval.reviews import build_index, review_text
from digikala_assistant.search.product_search import ProductSearcher

PRODUCTS = Path("data/processed/products.parquet")
REVIEWS = Path("data/processed/reviews.parquet")
INDEX_SAMPLE = Path("data/splits/index_sample.parquet")


@dataclass(frozen=True)
class Assistant:
    graph: Any
    titles: Mapping[int, str]
    ledger: Ledger
    review_texts: Callable[[Sequence[int]], dict[int, str]]

    def ask(self, query: str, product_ids: Sequence[int] = ()) -> AgentState:
        return self.graph.invoke({"query": query, "product_ids": list(product_ids)})


def build_assistant(
    model: str = "gemma4:12b",
    base_url: str | None = None,
    embedder: str = "bge-m3",
    products: Path = PRODUCTS,
    reviews: Path = REVIEWS,
    index_sample: Path = INDEX_SAMPLE,
) -> Assistant:
    base_url = base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    con = duckdb.connect()
    stats = load_stats(con, products, reviews, index_sample)
    corpus_ids, corpus_docs = load_product_corpus(con, products, index_sample)
    names = sorted({item.category2 for item in stats})
    plain = CategoryIndex(names)
    ledger = Ledger()
    extract_client = build_client(model, base_url, ledger, "extract")
    extract = make_predictor(extract_client, "choose", plain, 10)
    categories = ExactFirstIndex(names, plain)
    searcher = ProductSearcher(stats, corpus_ids, corpus_docs, extract, categories)
    retriever = HybridReviewRetriever(build_index(con, index_sample), build_embedder(embedder))
    qa_client = build_generation_client(model, base_url, ledger, "qa")
    prompt = load_prompt()
    titles = dict(
        con.execute(
            f"""
            SELECT product_id, title FROM read_parquet('{products}')
            WHERE product_id IN (SELECT DISTINCT product_id FROM read_parquet('{index_sample}'))
            """
        ).fetchall()
    )

    analytics_client = build_analytics_client(model, base_url, ledger)
    analytics_extract = make_extractor(analytics_client, plain.rank, 10)
    flow = AnalyticsFlow(CategoryAnalytics(stats), analytics_extract, categories, titles)

    def answer(question: str, product_id: int):
        return answer_review_question(qa_client, retriever, prompt, question, product_id)

    rewrite = make_aspect_rewriter(build_aspect_client(model, base_url, ledger))

    def compare(question: str, product_ids: tuple[int, int]):
        return compare_by_aspect(rewrite, qa_client, retriever, prompt, question, product_ids)

    def review_texts(ids: Sequence[int]) -> dict[int, str]:
        if not ids:
            return {}
        listing = ", ".join(str(int(comment_id)) for comment_id in ids)
        rows = (
            con.cursor()
            .execute(
                "SELECT comment_id, title, body, advantages, disadvantages "
                f"FROM read_parquet('{index_sample}') WHERE comment_id IN ({listing})"
            )
            .fetchall()
        )
        return {cid: " | ".join(review_text(*rest).split("\n")) for cid, *rest in rows}

    tools = AgentTools(
        classify=make_classifier(build_router_client(model, base_url, ledger)),
        answer=answer,
        compare=compare,
        search=searcher.search,
        titles=titles,
        analytics=flow.answer,
    )
    return Assistant(build_graph(tools), titles, ledger, review_texts)
