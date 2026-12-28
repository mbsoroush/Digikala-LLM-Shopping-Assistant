"""LLM filter extraction scored on the hard set, next to the rule baseline.

Two variants share one prompt style and a JSON-schema constrained reply:
- free: the model writes the product-type phrase, which BM25 maps to a category.
- choose: the model picks a category from the BM25 top candidates, or none.
- choose_rule: choose, with satisfaction from the keyword rule (as the app runs).

Prompts are tuned on the dev half of the hard set only; the test half stays frozen until
the final comparison. Invalid replies and failed calls count as wrong on every field.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import duckdb
import typer

from digikala_assistant.evaluation.candidates import load_stats
from digikala_assistant.evaluation.extraction import (
    CategoryIndex,
    ExtractedFilters,
    rule_extract,
)
from digikala_assistant.evaluation.extraction_hard import FIELDS, load_hard_set, score_hard
from digikala_assistant.evaluation.schema import assign_split
from digikala_assistant.llm.factory import make_inner_client
from digikala_assistant.llm.ledger import AccountingClient, Ledger
from digikala_assistant.llm.retry import RetryingClient
from digikala_assistant.llm.types import RUN_ABORTING, LLMClient, LLMError, Message

app = typer.Typer(add_completion=False)

MODES = ("free", "choose", "choose_rule")
MAX_TOKENS = 120

_FIELDS_TEXT = (
    "- cheap: true only if the user wants a low price or has a limited budget. "
    "false if price does not matter or the user does not want a cheap product.\n"
    '- satisfaction: "high" only if the user demands exceptional buyer satisfaction. '
    'Otherwise "normal".\n'
    "Judge the meaning of the whole sentence, not single words."
)
SYSTEM_FREE = (
    "You extract shopping constraints from a Persian request. Reply with JSON only.\n"
    "Fields:\n"
    "- category: the product type the user wants, in Persian, using the user's own "
    "words. Use an empty string if the request is not about a product.\n" + _FIELDS_TEXT
)
SYSTEM_CHOOSE = (
    "You extract shopping constraints from a Persian request. Reply with JSON only.\n"
    "You get a list of product categories and a request.\n"
    "Fields:\n"
    "- category: copy exactly one name from the list that matches the product the user "
    "wants. Use an empty string if no listed category fits or the request is not "
    "about a product.\n" + _FIELDS_TEXT
)

EXAMPLES_FREE = (
    (
        "یه کیف دوشی می‌خوام که به صرفه باشه و خریدارا ازش راضی باشن",
        ("کیف دوشی", True, "normal"),
    ),
    (
        "هر قیمتی باشه اوکیه، یه عطر می‌خوام که همه ازش کلی تعریف کرده باشن",
        ("عطر", False, "high"),
    ),
    (
        "یه شامپو می‌خوام که ارزون نباشه ولی خریدارا ازش راضی باشن",
        ("شامپو", False, "normal"),
    ),
    ("یه تلویزیون پنجاه اینچ می‌خوام", ("", False, "normal")),
)
EXAMPLES_CHOOSE = (
    (
        ("کیف دوشی", "کیف پول", "کیف دستی"),
        "یه کیف دوشی می‌خوام که به صرفه باشه و خریدارا ازش راضی باشن",
        ("کیف دوشی", True, "normal"),
    ),
    (
        ("عطر زنانه", "عطر مردانه", "ست عطر"),
        "هر قیمتی باشه اوکیه، یه عطر مردونه می‌خوام که همه ازش کلی تعریف کرده باشن",
        ("عطر مردانه", False, "high"),
    ),
    (
        ("کیف دوشی", "کیف پول", "کیف دستی"),
        "یه تلویزیون پنجاه اینچ می‌خوام",
        ("", False, "normal"),
    ),
)


def _answer(values: tuple[str, bool, str]) -> str:
    category, cheap, satisfaction = values
    payload = {"category": category, "cheap": cheap, "satisfaction": satisfaction}
    return json.dumps(payload, ensure_ascii=False)


def parse_filters(text: str) -> ExtractedFilters | None:
    try:
        return ExtractedFilters.model_validate_json(text)
    except ValueError:
        return None


def format_choose_prompt(query: str, candidates: Sequence[str]) -> str:
    listing = "\n".join(f"- {name}" for name in candidates)
    return f"Categories:\n{listing}\n\nRequest: {query}"


def free_messages(query: str) -> list[Message]:
    messages = [Message("system", SYSTEM_FREE)]
    for user, values in EXAMPLES_FREE:
        messages += [Message("user", user), Message("assistant", _answer(values))]
    messages.append(Message("user", query))
    return messages


def choose_messages(query: str, candidates: Sequence[str]) -> list[Message]:
    messages = [Message("system", SYSTEM_CHOOSE)]
    for example_candidates, user, values in EXAMPLES_CHOOSE:
        prompt = format_choose_prompt(user, example_candidates)
        messages += [Message("user", prompt), Message("assistant", _answer(values))]
    messages.append(Message("user", format_choose_prompt(query, candidates)))
    return messages


def make_predictor(
    client: LLMClient, mode: str, index: CategoryIndex, n_candidates: int = 10
) -> Callable[[str], ExtractedFilters | None]:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")

    def predict(query: str) -> ExtractedFilters | None:
        if mode == "free":
            messages = free_messages(query)
        else:
            messages = choose_messages(query, index.rank(query, n_candidates))
        try:
            response = client.complete(messages, temperature=0.0, max_tokens=MAX_TOKENS)
        except RUN_ABORTING:
            raise
        except LLMError:
            return None
        found = parse_filters(response.text)
        if mode == "choose_rule" and found is not None:
            rule = {"satisfaction": rule_extract(query).satisfaction}
            return found.model_copy(update=rule)
        return found

    return predict


class ExactFirstIndex:
    """Return an exact category name as the top hit; otherwise fall back to BM25."""

    def __init__(self, names: Sequence[str], base: CategoryIndex) -> None:
        self._names = set(names)
        self._base = base

    def rank(self, phrase: str, top_k: int = 3) -> list[str]:
        if phrase in self._names:
            return [phrase]
        return self._base.rank(phrase, top_k)


def candidate_recall(items: Sequence[dict[str, Any]], index: CategoryIndex, k: int) -> float:
    in_scope = [item for item in items if item["category"] is not None]
    if not in_scope:
        raise ValueError("no in-scope items")
    hits = sum(item["category"] in index.rank(item["query"], k) for item in in_scope)
    return hits / len(in_scope)


def select_hard(items: Sequence[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    if split == "all":
        return list(items)
    if split not in ("dev", "test"):
        raise ValueError("split must be dev, test, or all")
    return [item for item in items if assign_split(item["id"]) == split]


def build_client(model: str, base_url: str, ledger: Ledger, task: str) -> LLMClient:
    schema = ExtractedFilters.model_json_schema()
    think = False if model.startswith("gemma4") else None
    inner = make_inner_client(model, base_url=base_url, response_schema=schema, think=think)
    accounted = AccountingClient(inner, ledger, task=task)
    return RetryingClient(accounted, max_attempts=3, base_delay=1.0)


def run_mode(
    items: Sequence[dict[str, Any]],
    client: LLMClient,
    mode: str,
    scoring_index: ExactFirstIndex,
    plain_index: CategoryIndex,
    n_candidates: int,
) -> tuple[dict[str, dict[str, float]], int]:
    predict = make_predictor(client, mode, plain_index, n_candidates)
    cache: dict[str, ExtractedFilters | None] = {}

    def cached(query: str) -> ExtractedFilters | None:
        if query not in cache:
            cache[query] = predict(query)
        return cache[query]

    scores = score_hard(items, cached, scoring_index)
    failed = sum(1 for prediction in cache.values() if prediction is None)
    return scores, failed


def print_scores(label: str, scores: dict[str, dict[str, float]]) -> None:
    for name in sorted(scores, key=lambda key: (key != "overall", key)):
        row = scores[name]
        values = " ".join(f"{field}={row[field]:.2f}" for field in FIELDS)
        typer.echo(f"{label:8}{name:18} n={int(row['n']):2d} {values}")


@app.command()
def main(
    hard_set: Path = Path("evals/golden/hard_extraction.json"),
    products: Path = Path("data/processed/products.parquet"),
    reviews: Path = Path("data/processed/reviews.parquet"),
    index_sample: Path = Path("data/splits/index_sample.parquet"),
    model: str = "gemma3:4b",
    modes: str = "free,choose,choose_rule",
    split: str = "dev",
    limit: int = 0,
    base_url: str = "http://localhost:11434",
    n_candidates: int = 10,
    out_dir: Path = Path("evals/results"),
) -> None:
    items = select_hard(load_hard_set(hard_set), split)
    if limit:
        items = items[:limit]
    stats = load_stats(duckdb.connect(), products, reviews, index_sample)
    names = sorted({entry.category2 for entry in stats})
    plain_index = CategoryIndex(names)
    scoring_index = ExactFirstIndex(names, plain_index)
    typer.echo(f"model={model} split={split} items={len(items)} categories={len(names)}")

    results: dict[str, Any] = {"rule": score_hard(items, rule_extract, plain_index)}
    print_scores("rule", results["rule"])
    ledger = Ledger()
    failures: dict[str, int] = {}
    for mode in [part.strip() for part in modes.split(",") if part.strip()]:
        if mode not in MODES:
            raise typer.BadParameter(f"unknown mode {mode!r}; use {MODES}")
        client = build_client(model, base_url, ledger, f"extract_{mode}")
        scores, failed = run_mode(items, client, mode, scoring_index, plain_index, n_candidates)
        results[mode] = scores
        failures[mode] = failed
        print_scores(mode, scores)
        typer.echo(f"{mode}: failed or invalid replies: {failed}/{len(items)}")
        if failed == len(items):
            typer.echo(
                "warning: every reply failed. Is `ollama serve` running and the model pulled?"
            )
        if mode == "choose":
            recall = candidate_recall(items, plain_index, n_candidates)
            results["candidate_recall"] = recall
            typer.echo(f"BM25 top-{n_candidates} candidate recall (in-scope items): {recall:.2f}")

    summary = ledger.summary()
    for task, row in summary.items():
        typer.echo(
            f"{task}: requests={int(row['requests'])} errors={int(row['errors'])} "
            f"tokens in/out={int(row['input_tokens'])}/{int(row['output_tokens'])} "
            f"latency p50={row['latency_p50_s']:.2f}s p95={row['latency_p95_s']:.2f}s"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_model = model.replace(":", "-").replace("/", "-")
    path = out_dir / f"extraction_llm_{safe_model}_{split}.json"
    payload = {
        "model": model,
        "split": split,
        "n_items": len(items),
        "failures": failures,
        "results": results,
        "ledger": summary,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    typer.echo(f"wrote {path}")


if __name__ == "__main__":
    app()
