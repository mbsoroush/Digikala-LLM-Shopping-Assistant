"""Intent routing on the routing set: the LLM router, a keyword rule and the majority class.

Default is the dev split; the test split stays frozen until the final comparison. Items the
two blind annotators did not both confirm are flagged "split" and are also scored apart.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import typer

from digikala_assistant.evaluation.stats import bootstrap_ci
from digikala_assistant.graph.agent import INTENTS
from digikala_assistant.graph.router import EXAMPLES, build_router_client, classify_intent
from digikala_assistant.llm.ledger import Ledger

app = typer.Typer(add_completion=False)

COMPARE_MARKERS = ("کدوم بهتر", "کدومشون", "فرقشون", "مقایسه", "بهتره")
SERVICE_MARKERS = ("سفارش", "ارسال", "تخفیف", "مرجوع", "سلام", "ممنون", "مرسی")
SEARCH_MARKERS = ("می‌خوام", "میخوام", "پیشنهاد", "دنبال")
ANALYTICS_MARKERS = ("برند", "درصد", "میانگین", "آمار", "رضایت مشتری")
RULES = (
    (COMPARE_MARKERS, "compare"),
    (ANALYTICS_MARKERS, "analytics"),
    (SERVICE_MARKERS, "unsupported"),
    (SEARCH_MARKERS, "search"),
)


def rule_route(query: str) -> str:
    for markers, intent in RULES:
        if any(marker in query for marker in markers):
            return intent
    return "review_qa"


def accuracy(rows: list[dict], predicted: list[str | None], unanimous_only: bool = False) -> str:
    pairs = [
        (row["intent"], guess)
        for row, guess in zip(rows, predicted, strict=True)
        if not unanimous_only or row["annotators"] == "unanimous"
    ]
    return f"{sum(gold == guess for gold, guess in pairs)}/{len(pairs)}"


@app.command()
def main(
    routing: Path = Path("evals/golden/routing/routing_v2.jsonl"),
    model: str = "gemma4:12b",
    split: str = "dev",
    base_url: str = "http://localhost:11434",
    n_boot: int = 2000,
    seed: int = 42,
    out_dir: Path = Path("evals/results"),
) -> None:
    if split != "dev":
        typer.echo("note: the test split is frozen; use it only for final numbers")
    every = [json.loads(line) for line in routing.read_text("utf-8").strip().split("\n")]
    leaked = {text for text, _ in EXAMPLES} & {row["query"] for row in every}
    assert not leaked, "a few-shot example is in the routing set"
    rows = [row for row in every if row["split"] == split]
    ledger = Ledger()
    client = build_router_client(model, base_url, ledger)
    majority = Counter(row["intent"] for row in rows).most_common(1)[0][0]
    systems: dict[str, list[str | None]] = {
        "llm": [classify_intent(client, row["query"]) for row in rows],
        "rule": [rule_route(row["query"]) for row in rows],
        "majority": [majority] * len(rows),
    }
    typer.echo(f"split={split} n={len(rows)} model={model} majority={majority}")
    summary = {}
    for name, predicted in systems.items():
        hits = [float(row["intent"] == guess) for row, guess in zip(rows, predicted, strict=True)]
        mean, low, high = bootstrap_ci(hits, n_boot=n_boot, seed=seed)
        failed = sum(guess is None for guess in predicted)
        summary[name] = {"accuracy": mean, "ci": [low, high], "failed": failed}
        typer.echo(
            f"{name:9} accuracy {mean:.3f} [{low:.3f}, {high:.3f}] "
            f"({accuracy(rows, predicted)}), unanimous only {accuracy(rows, predicted, True)}, "
            f"failed {failed}"
        )
    llm = systems["llm"]
    typer.echo("confusion (rows gold, columns predicted): " + " ".join(INTENTS) + " none")
    for gold in INTENTS:
        counts = Counter(g for row, g in zip(rows, llm, strict=True) if row["intent"] == gold)
        cells = [counts[intent] for intent in (*INTENTS, None)]
        typer.echo(f"{gold:12}" + " ".join(f"{cell:3d}" for cell in cells))
    typer.echo("llm errors:")
    for row, guess in zip(rows, llm, strict=True):
        if guess != row["intent"]:
            shown = row["query"][:70]
            typer.echo(f"  gold={row['intent']} pred={guess} {row['annotators']} {shown}")
    stats = ledger.summary().get("route", {})
    typer.echo(f"latency p50 {stats.get('latency_p50_s')} s, errors {stats.get('errors')}")

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"routing_5intents_{split}_{model.replace(':', '-')}"
    (out_dir / f"{stem}.json").write_text(
        json.dumps({"model": model, "split": split, "n": len(rows), "systems": summary}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    lines = [
        json.dumps({"id": r["id"], "gold": r["intent"], "llm": g, "rule": q}, ensure_ascii=False)
        for r, g, q in zip(rows, llm, systems["rule"], strict=True)
    ]
    (out_dir / f"{stem}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    app()
