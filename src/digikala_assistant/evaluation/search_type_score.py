"""Score the blind type-match judgments of the top search results.

Grades: 2 the kind of product asked for, 1 related but not the thing itself (an accessory
or part), 0 a different kind. Merge rule: the lower grade of the two judges. Intervals
resample queries, because the results of one query are not independent.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import typer

from digikala_assistant.evaluation.stats import bootstrap_ci

app = typer.Typer(add_completion=False)

GRADES = (0, 1, 2)


def kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[g] * cb[g] for g in GRADES) / (n * n)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def share(grades: list[int], at_least: int) -> float:
    return sum(grade >= at_least for grade in grades) / len(grades)


@app.command()
def main(
    audit_dir: Path = Path("evals/golden/search_type_audit"),
    out_dir: Path = Path("evals/results"),
    n_boot: int = 2000,
    seed: int = 42,
) -> None:
    key = json.loads((audit_dir / "key.json").read_text("utf-8"))
    claude = json.loads((audit_dir / "judge_claude.json").read_text("utf-8"))
    chatgpt = json.loads((audit_dir / "judge_chatgpt.json").read_text("utf-8"))
    assert set(claude) == set(chatgpt) == set(key), "both judges must grade every line"
    labels = sorted(key)
    a = [int(claude[x]) for x in labels]
    b = [int(chatgpt[x]) for x in labels]
    agree = sum(x == y for x, y in zip(a, b, strict=True)) / len(labels)
    typer.echo(f"results {len(labels)}, exact agreement {agree:.2f}, kappa {kappa(a, b):.2f}")
    hard = [x for x, p, q in zip(labels, a, b, strict=True) if abs(p - q) == 2]
    typer.echo(f"hard disagreements (2 vs 0), merged as 0 for now: {len(hard)}")
    for label in hard:
        row = key[label]
        typer.echo(f"  {label} {row['query'][:45]} || {row['title'][:50]}")

    merged = {x: min(p, q) for x, p, q in zip(labels, a, b, strict=True)}
    by_query: dict[str, list[int]] = defaultdict(list)
    by_category: dict[str, list[int]] = defaultdict(list)
    by_rank: dict[int, list[int]] = defaultdict(list)
    for label in labels:
        row = key[label]
        by_query[row["item"]].append(merged[label])
        by_category[row["category"]].append(merged[label])
        by_rank[row["rank"]].append(merged[label])

    options = {"n_boot": n_boot, "seed": seed}
    exact = [share(v, 2) for v in by_query.values()]
    loose = [share(v, 1) for v in by_query.values()]
    summary = {
        "exact_type": list(bootstrap_ci(exact, **options)),
        "type_or_accessory": list(bootstrap_ci(loose, **options)),
    }
    counts = Counter(merged.values())
    typer.echo(f"merged grades: {dict(sorted(counts.items()))}")
    for name, (mean, low, high) in summary.items():
        typer.echo(f"{name:18} {mean:.3f} [{low:.3f}, {high:.3f}] over {len(by_query)} queries")
    for rank in sorted(by_rank):
        values = by_rank[rank]
        typer.echo(f"rank {rank}: exact type {share(values, 2):.2f} (n={len(values)})")

    typer.echo("worst categories by exact-type share (n results):")
    ranked = sorted(by_category.items(), key=lambda pair: (share(pair[1], 2), pair[0]))
    for category, values in ranked[:10]:
        typer.echo(f"  {share(values, 2):.2f} ({len(values)}) {category}")
    typer.echo("queries with no right-type result:")
    for item, values in by_query.items():
        if share(values, 2) == 0:
            first = next(r for r in key.values() if r["item"] == item)
            typer.echo(f"  {first['query'][:50]} || {first['title'][:45]}")

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_results": len(labels),
        "n_queries": len(by_query),
        "kappa": kappa(a, b),
        "merge": "lower grade",
        "summary": summary,
        "grade_counts": {str(g): counts[g] for g in GRADES},
    }
    path = out_dir / "search_type_audit_dev.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    typer.echo(f"wrote {path}")


if __name__ == "__main__":
    app()
