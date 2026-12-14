"""Merge two annotators' relevance grades and adjudications into the golden review-QA set.

Merge rule: where the annotators differ, the lower grade wins (a review counts as relevant,
or as a direct answer, only if both say so), except for hard disagreements (2 vs 0), where
the adjudicated grade is used. A sensitivity variant takes the higher grade instead.
Questions are split dev/test by product, so no product appears on both sides.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import typer

from digikala_assistant.evaluation.agreement import (
    first_annotator_grades,
    grade_vector,
    load_json_lenient,
    normalize_second,
)
from digikala_assistant.evaluation.review_qa_regrade import Regrade
from digikala_assistant.evaluation.schema import (
    GoldenItem,
    Provenance,
    ReviewJudgment,
    Task,
    save_items,
)

app = typer.Typer(add_completion=False)

RULES = ("min", "max")


def merge_grades(
    first: Sequence[int],
    second: Sequence[int],
    overrides: Mapping[int, int] | None = None,
    rule: str = "min",
) -> list[int]:
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}")
    pick = min if rule == "min" else max
    merged = [pick(a, b) for a, b in zip(first, second, strict=True)]
    for review, grade in (overrides or {}).items():
        merged[review - 1] = grade
    return merged


def build_items(
    first_labels: Mapping[str, Any],
    second: Mapping[str, tuple[Sequence[int], Sequence[int]]],
    adjudication: Mapping[str, Any] | None,
    mapping: Mapping[str, Any],
    rule: str = "min",
    regrade: Regrade | None = None,
) -> list[GoldenItem]:
    first = first_annotator_grades(first_labels)
    overrides_all = (adjudication or {}).get("overrides", {})
    unknown = set(overrides_all) - set(first)
    if unknown:
        raise ValueError(f"adjudication names unknown questions: {sorted(unknown)}")
    items: list[GoldenItem] = []
    for label, entry in first_labels["products"].items():
        review_map = mapping[label]["reviews"]
        n_reviews = len(review_map)
        for question in entry["questions"]:
            qid = question["id"]
            if qid not in second:
                raise ValueError(f"{qid} is missing from the second annotator")
            a, _ = grade_vector(n_reviews, *first[qid])
            b, _ = grade_vector(n_reviews, *second[qid])
            overrides = {int(key): value for key, value in overrides_all.get(qid, {}).items()}
            if regrade:
                a, b, overrides = regrade.apply(label, qid, a, b, overrides)
            merged = merge_grades(a, b, overrides, rule)
            relevant = [
                ReviewJudgment(comment_id=review_map[str(position)], grade=grade)
                for position, grade in enumerate(merged, start=1)
                if grade >= 1
            ]
            items.append(
                GoldenItem(
                    id=f"qa-{qid}",
                    task=Task.REVIEW_QA,
                    query=question["text"],
                    product_ids=[mapping[label]["product_id"]],
                    relevant_reviews=relevant,
                    reference_answer={
                        "answerable": question["kind"] == "answerable",
                        "reviews_graded": n_reviews,
                        "grade2": merged.count(2),
                        "grade1": merged.count(1),
                    },
                    reference_notes=(
                        f"{question['basis']} Merge rule: {rule} of two LLM annotators, "
                        "adjudicated overrides applied."
                    ),
                    provenance=Provenance(
                        source="llm_annotated",
                        generator=f"claude + chatgpt; adjudicated by claude; merge={rule}",
                    ),
                )
            )
    return items


def review_qa_splits(items: Sequence[GoldenItem], test_frac: float = 0.5) -> dict[str, str]:
    """Product-grouped dev/test split: products ranked by a hash, the first share is test."""
    products = sorted({item.product_ids[0] for item in items})
    ranked = sorted(
        products, key=lambda pid: hashlib.sha256(f"review-qa-{pid}".encode()).hexdigest()
    )
    test = set(ranked[: round(len(ranked) * test_frac)])
    return {item.id: "test" if item.product_ids[0] in test else "dev" for item in items}


def summarize(items: Sequence[GoldenItem], splits: Mapping[str, str]) -> list[str]:
    lines = []
    for split in ("dev", "test"):
        part = [item for item in items if splits[item.id] == split]
        answerable = [item for item in part if item.reference_answer["answerable"]]
        products = len({item.product_ids[0] for item in part})
        judgments = sum(len(item.relevant_reviews) for item in part)
        lines.append(
            f"  {split}: {len(part)} questions, {products} products, "
            f"{len(answerable)} answerable, {judgments} relevant judgments"
        )
    return lines


@app.command()
def main(
    labels_dir: Path = Path("evals/golden/review_qa"),
    batches: str = "1,2",
) -> None:
    regrade = Regrade.load(labels_dir)
    if regrade and (pending := regrade.pending()):
        typer.echo("needs adjudication:\n" + "\n".join(pending))
        raise typer.Exit(1)
    variants: dict[str, list[GoldenItem]] = {rule: [] for rule in RULES}
    overrides_applied = 0
    for number in [int(part) for part in batches.split(",") if part.strip()]:
        tag = f"{number:02d}"
        first_labels = load_json_lenient(labels_dir / f"labels_batch_{tag}.json")
        second_file = labels_dir / f"labels_batch_{tag}_annotator2.json"
        second = normalize_second(load_json_lenient(second_file))
        mapping = json.loads((labels_dir / f"batch_{tag}_map.json").read_text(encoding="utf-8"))
        adjudication_file = labels_dir / f"adjudication_batch_{tag}.json"
        adjudication = None
        if adjudication_file.exists():
            adjudication = load_json_lenient(adjudication_file)
            overrides_applied += sum(len(v) for v in adjudication["overrides"].values())
        for rule in RULES:
            variants[rule] += build_items(
                first_labels, second, adjudication, mapping, rule, regrade
            )
    typer.echo(f"adjudication overrides applied: {overrides_applied}")
    for rule, items in variants.items():
        name = "golden_review_qa.jsonl" if rule == "min" else "golden_review_qa_max.jsonl"
        save_items(items, labels_dir / name)
        typer.echo(f"{rule}-merge: {len(items)} items -> {labels_dir / name}")
        for line in summarize(items, review_qa_splits(items)):
            typer.echo(line)


if __name__ == "__main__":
    app()
