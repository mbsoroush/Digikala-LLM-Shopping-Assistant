"""Evaluate grounded review answers on the golden review-QA set.

Contexts come from hybrid retrieval (BM25 + a dense model, fused by rank) or, as a control,
from random reviews of the same product. A control that still yields confident cited
answers would show that citation checks alone prove little. Citations are scored against
the golden relevance labels; unanswerable questions are scored on abstention. Claim-level
faithfulness (does the cited review support the sentence) needs a judge and is not
measured here. Reported on the dev split by default; the test split stays frozen.
"""

from __future__ import annotations

import gc
import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import duckdb
import typer

from digikala_assistant.evaluation.dense_retrieval import dense_runs, product_chunks, rrf
from digikala_assistant.evaluation.review_qa_import import review_qa_splits
from digikala_assistant.evaluation.review_retrieval import ranked_comments
from digikala_assistant.evaluation.schema import GoldenItem, load_items
from digikala_assistant.generation.grounded import (
    PROMPT_VERSION,
    Generation,
    build_generation_client,
    cited_comment_ids,
    generate,
    load_prompt,
    render_answer,
)
from digikala_assistant.llm.ledger import Ledger
from digikala_assistant.retrieval.dense import build_embedder
from digikala_assistant.retrieval.reviews import Chunk, build_index

app = typer.Typer(add_completion=False)

MODES = ("hybrid", "random")


def _grades(item: GoldenItem) -> dict[int, int]:
    return {judgment.comment_id: judgment.grade for judgment in item.relevant_reviews}


def score_generations(records: Sequence[tuple[GoldenItem, Generation]]) -> dict[str, Any]:
    answerable = [(i, g) for i, g in records if i.reference_answer["answerable"]]
    unanswerable = [(i, g) for i, g in records if not i.reference_answer["answerable"]]
    cited = relevant = direct = 0
    for item, generation in answerable:
        grades = _grades(item)
        for comment_id in cited_comment_ids(generation):
            cited += 1
            relevant += grades.get(comment_id, 0) >= 1
            direct += grades.get(comment_id, 0) == 2
    return {
        "n": len(records),
        "parsed": sum(g.verdict.parsed for _, g in records),
        "format_ok": sum(g.verdict.ok for _, g in records),
        "answerable": len(answerable),
        "answered": sum(g.verdict.parsed and not g.verdict.abstained for _, g in answerable),
        "abstained_answerable": sum(g.verdict.abstained for _, g in answerable),
        "unanswerable": len(unanswerable),
        "abstained_unanswerable": sum(g.verdict.abstained for _, g in unanswerable),
        "cited": cited,
        "cited_relevant": relevant,
        "cited_direct": direct,
        "invalid_ids": sum(len(g.verdict.invalid_ids) for _, g in records),
        "citation_precision": relevant / cited if cited else float("nan"),
    }


def timing_summary(generations: Sequence[Generation]) -> dict[str, float]:
    ok = [g for g in generations if g.error is None]
    summary = {"requests": len(generations), "errors": len(generations) - len(ok)}
    if not ok:
        return {
            **summary,
            "mean_input_tokens": 0.0,
            "mean_output_tokens": 0.0,
            "latency_p50_s": 0.0,
            "latency_p95_s": 0.0,
        }
    latencies = sorted(g.latency_s for g in ok)

    def percentile(fraction: float) -> float:
        return latencies[max(0, math.ceil(fraction * len(latencies)) - 1)]

    return {
        **summary,
        "mean_input_tokens": sum(g.input_tokens for g in ok) / len(ok),
        "mean_output_tokens": sum(g.output_tokens for g in ok) / len(ok),
        "latency_p50_s": percentile(0.5),
        "latency_p95_s": percentile(0.95),
    }


def random_context(
    item: GoldenItem, by_product: Mapping[int, Sequence[Chunk]], k: int, seed: int
) -> list[Chunk]:
    firsts = sorted(
        (c for c in by_product.get(item.product_ids[0], ()) if c.part == 0),
        key=lambda chunk: chunk.comment_id,
    )
    rng = random.Random(f"{seed}-{item.id}")
    return rng.sample(firsts, min(k, len(firsts)))


def retrieve(
    items: Sequence[GoldenItem], index_sample: Path, embedder_name: str, depth: int
) -> tuple[dict[int, list[Chunk]], dict[str, list[int]], dict[str, float]]:
    con = duckdb.connect()
    bm25_index = build_index(con, index_sample)
    by_product = product_chunks(con, index_sample, sorted({i.product_ids[0] for i in items}))
    bm25 = {i.id: ranked_comments(bm25_index, i.product_ids[0], i.query, 0.0, depth) for i in items}
    embedder = build_embedder(embedder_name)
    dense, dense_top = dense_runs(embedder, items, by_product, depth)
    del embedder
    gc.collect()
    fused = {i.id: rrf([bm25[i.id], dense[i.id]]) for i in items}
    return by_product, fused, dense_top


def contexts_for(
    mode: str,
    items: Sequence[GoldenItem],
    by_product: Mapping[int, Sequence[Chunk]],
    fused: Mapping[str, Sequence[int]],
    k: int,
    seed: int,
) -> dict[str, list[Chunk]]:
    if mode == "random":
        return {item.id: random_context(item, by_product, k, seed) for item in items}
    first = {c.comment_id: c for chunks in by_product.values() for c in chunks if c.part == 0}
    return {item.id: [first[cid] for cid in fused[item.id][:k] if cid in first] for item in items}


def _finite(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


def record(
    mode: str, item: GoldenItem, generation: Generation, dense_top: Mapping[str, float]
) -> dict[str, Any]:
    answer = generation.answer
    return {
        "mode": mode,
        "id": item.id,
        "answerable": item.reference_answer["answerable"],
        "query": item.query,
        "context_comment_ids": list(generation.context_ids),
        "dense_top_similarity": _finite(dense_top.get(item.id)),
        "output": generation.text,
        "abstain": answer.abstain if answer else None,
        "claims": [claim.model_dump() for claim in answer.claims] if answer else None,
        "verdict": asdict(generation.verdict),
        "cited_comment_ids": cited_comment_ids(generation),
        "latency_s": generation.latency_s,
        "input_tokens": generation.input_tokens,
        "output_tokens": generation.output_tokens,
        "error": generation.error,
    }


def print_summary(mode: str, stats: Mapping[str, Any], timing: Mapping[str, float]) -> None:
    typer.echo(
        f"{mode}: parsed {stats['parsed']}/{stats['n']}, "
        f"format ok {stats['format_ok']}/{stats['n']}"
    )
    typer.echo(
        f"  answerable: answered {stats['answered']}/{stats['answerable']}, "
        f"abstained {stats['abstained_answerable']} | unanswerable: "
        f"abstained {stats['abstained_unanswerable']}/{stats['unanswerable']}"
    )
    typer.echo(
        f"  citations: {stats['cited']} (relevant {stats['cited_relevant']}, "
        f"direct {stats['cited_direct']}, precision {stats['citation_precision']:.2f}), "
        f"invalid ids {stats['invalid_ids']}"
    )
    typer.echo(
        f"  per request: tokens in/out {timing['mean_input_tokens']:.0f}/"
        f"{timing['mean_output_tokens']:.0f}, latency p50 {timing['latency_p50_s']:.2f}s "
        f"p95 {timing['latency_p95_s']:.2f}s, errors {int(timing['errors'])}"
    )


@app.command()
def main(
    golden: Path = Path("evals/golden/review_qa/golden_review_qa.jsonl"),
    index_sample: Path = Path("data/splits/index_sample.parquet"),
    model: str = "gemma3:4b",
    embedder: str = "bge-m3",
    split: str = "dev",
    modes: str = "hybrid,random",
    k: int = 5,
    depth: int = 30,
    limit: int = 0,
    show: int = 3,
    seed: int = 42,
    prompt: str = PROMPT_VERSION,
    base_url: str = "http://localhost:11434",
    out_dir: Path = Path("evals/results"),
) -> None:
    if split not in ("dev", "test", "all"):
        raise typer.BadParameter("split must be dev, test, or all")
    wanted = [part.strip() for part in modes.split(",") if part.strip()]
    for mode in wanted:
        if mode not in MODES:
            raise typer.BadParameter(f"unknown mode {mode!r}; use {MODES}")
    all_items = load_items(golden)
    splits = review_qa_splits(all_items)
    items = sorted(
        (i for i in all_items if split == "all" or splits[i.id] == split), key=lambda i: i.id
    )
    if limit:
        items = items[:limit]
    typer.echo(f"split={split} questions={len(items)} model={model} prompt={prompt}")

    by_product, fused, dense_top = retrieve(items, index_sample, embedder, depth)
    system_prompt = load_prompt(prompt)
    ledger = Ledger()
    summaries: dict[str, Any] = {}
    records: list[dict[str, Any]] = []
    for mode in wanted:
        contexts = contexts_for(mode, items, by_product, fused, k, seed)
        client = build_generation_client(model, base_url, ledger, f"qa_{mode}")
        generations = []
        for item in items:
            context = [(chunk.comment_id, chunk.text) for chunk in contexts[item.id]]
            generations.append(generate(client, item.query, context, system_prompt))
        pairs = list(zip(items, generations, strict=True))
        stats = score_generations(pairs)
        timing = timing_summary(generations)
        print_summary(mode, stats, timing)
        for item, generation in pairs[:show]:
            rendered = render_answer(generation).replace("\n", "\n     ")
            typer.echo(f"  Q: {item.query}")
            typer.echo(f"  A: {rendered or '(no output: ' + str(generation.error) + ')'}")
        summaries[mode] = {
            "scores": {
                key: (None if isinstance(v, float) and math.isnan(v) else v)
                for key, v in stats.items()
            },
            "timing": timing,
        }
        records += [record(mode, i, g, dense_top) for i, g in pairs]

    out_dir.mkdir(parents=True, exist_ok=True)
    safe_model = model.replace(":", "-").replace("/", "-")
    stem = f"generation_{split}_{safe_model}{f'_limit{limit}' if limit else ''}"
    if prompt != PROMPT_VERSION:
        stem += f"_{prompt}"
    (out_dir / f"{stem}.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8"
    )
    payload = {
        "model": model,
        "embedder": embedder,
        "prompt": prompt,
        "split": split,
        "k": k,
        "modes": summaries,
    }
    (out_dir / f"{stem}.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    typer.echo(f"wrote {out_dir / stem}.json and .jsonl")


if __name__ == "__main__":
    app()
