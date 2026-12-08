"""Agreement between two annotators of review relevance (grades 0, 1, 2).

Compares the first annotator's label file with a second annotator's reply, reports Cohen's
kappa and per-question agreement, and lists every disagreement with the review text, most
severe first. Reviews missing from a grade list count as 0, as in the annotation protocol.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import typer

app = typer.Typer(add_completion=False)

GRADES = (0, 1, 2)
_REVIEW_LINE = re.compile(r"^\[(\d+)\]\s?(.*)$")


def load_json_lenient(path: Path) -> dict:
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("```"):
        lines = text.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines)
    return json.loads(text)


def _ints(values) -> list[int]:
    return [int(value) for value in (values or [])]


def normalize_second(data: Mapping) -> dict[str, tuple[list[int], list[int]]]:
    """Accept {"B1P1": {"Q1": {...}}} or {"B1P1-Q1": {...}}; return qid -> (grade2, grade1)."""
    result: dict[str, tuple[list[int], list[int]]] = {}
    for key, value in data.items():
        if not isinstance(value, Mapping):
            continue
        if "grade2" in value or "grade1" in value:
            result[key] = (_ints(value.get("grade2")), _ints(value.get("grade1")))
            continue
        for question_key, grades in value.items():
            if isinstance(grades, Mapping):
                qid = question_key if "-" in question_key else f"{key}-{question_key}"
                result[qid] = (_ints(grades.get("grade2")), _ints(grades.get("grade1")))
    return result


def first_annotator_grades(labels: Mapping) -> dict[str, tuple[list[int], list[int]]]:
    return {
        question["id"]: (list(question["grade2"]), list(question["grade1"]))
        for entry in labels["products"].values()
        for question in entry["questions"]
    }


def grade_vector(
    n_reviews: int, grade2: Sequence[int], grade1: Sequence[int]
) -> tuple[list[int], list[str]]:
    grades = [0] * n_reviews
    problems: list[str] = []
    for level, indices in ((1, grade1), (2, grade2)):
        for index in indices:
            if 1 <= index <= n_reviews:
                grades[index - 1] = level
            else:
                problems.append(f"review number {index} is outside 1..{n_reviews}")
    return grades, problems


def cohens_kappa(
    first: Sequence[int], second: Sequence[int], labels: Sequence[int] = GRADES
) -> float:
    n = len(first)
    if n == 0 or n != len(second):
        raise ValueError("kappa needs two non-empty sequences of equal length")
    observed = sum(x == y for x, y in zip(first, second, strict=True)) / n
    first_counts, second_counts = Counter(first), Counter(second)
    expected = sum(first_counts[label] / n * second_counts[label] / n for label in labels)
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def binarize(grades: Sequence[int], threshold: int) -> list[int]:
    return [int(grade >= threshold) for grade in grades]


def parse_batch_text(text: str) -> dict[str, dict[int, str]]:
    reviews: dict[str, dict[int, str]] = {}
    label: str | None = None
    for line in text.splitlines():
        if line.startswith("### "):
            label = line[4:].split(" | ")[0].strip()
            reviews[label] = {}
        elif label is not None:
            match = _REVIEW_LINE.match(line)
            if match:
                reviews[label][int(match.group(1))] = match.group(2)
    return reviews


def compare_batch(
    first: Mapping[str, tuple[Sequence[int], Sequence[int]]],
    second: Mapping[str, tuple[Sequence[int], Sequence[int]]],
    review_counts: Mapping[str, int],
) -> tuple[dict[str, tuple[list[int], list[int]]], list[str]]:
    vectors: dict[str, tuple[list[int], list[int]]] = {}
    problems: list[str] = []
    for qid, (grade2, grade1) in first.items():
        if qid not in second:
            problems.append(f"{qid}: missing from the second annotator")
            continue
        n_reviews = review_counts[qid.split("-")[0]]
        a, a_problems = grade_vector(n_reviews, grade2, grade1)
        b, b_problems = grade_vector(n_reviews, *second[qid])
        problems += [f"{qid} (first): {p}" for p in a_problems]
        problems += [f"{qid} (second): {p}" for p in b_problems]
        vectors[qid] = (a, b)
    extra = sorted(set(second) - set(first))
    problems += [f"{qid}: not in the first annotator's file" for qid in extra]
    return vectors, problems


@dataclass(frozen=True)
class Disagreement:
    question_id: str
    review: int
    first: int
    second: int

    @property
    def severity(self) -> int:
        return abs(self.first - self.second)


def find_disagreements(
    vectors: Mapping[str, tuple[list[int], list[int]]],
) -> list[Disagreement]:
    rows = [
        Disagreement(qid, position, x, y)
        for qid, (a, b) in vectors.items()
        for position, (x, y) in enumerate(zip(a, b, strict=True), start=1)
        if x != y
    ]
    rows.sort(key=lambda row: (-row.severity, row.question_id, row.review))
    return rows


@app.command()
def main(
    labels_dir: Path = Path("evals/golden/review_qa"),
    batches_dir: Path = Path("scratch/qa_batches"),
    batches: str = "1,2",
    max_print: int = 60,
) -> None:
    all_first: list[int] = []
    all_second: list[int] = []
    for number in [int(part) for part in batches.split(",") if part.strip()]:
        tag = f"{number:02d}"
        second_path = labels_dir / f"labels_batch_{tag}_annotator2.json"
        if not second_path.exists():
            typer.echo(f"batch {number}: {second_path} not found, skipped")
            continue
        first_labels = load_json_lenient(labels_dir / f"labels_batch_{tag}.json")
        second = normalize_second(load_json_lenient(second_path))
        mapping = json.loads((batches_dir / f"batch_{tag}_map.json").read_text(encoding="utf-8"))
        counts = {label: len(entry["reviews"]) for label, entry in mapping.items()}
        texts = parse_batch_text((batches_dir / f"batch_{tag}.txt").read_text(encoding="utf-8"))
        meta = {
            question["id"]: question
            for entry in first_labels["products"].values()
            for question in entry["questions"]
        }
        vectors, problems = compare_batch(first_annotator_grades(first_labels), second, counts)
        for problem in problems[:10]:
            typer.echo(f"  problem: {problem}")
        if not vectors:
            typer.echo(f"batch {number}: nothing to compare")
            continue

        a = [grade for pair in vectors.values() for grade in pair[0]]
        b = [grade for pair in vectors.values() for grade in pair[1]]
        all_first += a
        all_second += b
        exact = sum(x == y for x, y in zip(a, b, strict=True)) / len(a)
        both = sum(x >= 1 and y >= 1 for x, y in zip(a, b, strict=True))
        either = sum(x >= 1 or y >= 1 for x, y in zip(a, b, strict=True))
        typer.echo(f"\nbatch {number}: {len(a)} pairs, exact agreement {exact:.3f}")
        kappa_all = cohens_kappa(a, b)
        kappa_rel = cohens_kappa(binarize(a, 1), binarize(b, 1), (0, 1))
        kappa_ans = cohens_kappa(binarize(a, 2), binarize(b, 2), (0, 1))
        typer.echo(
            f"  kappa 0/1/2 = {kappa_all:.3f} | relevant (>=1) = {kappa_rel:.3f} | "
            f"answers (==2) = {kappa_ans:.3f}"
        )
        typer.echo(f"  overlap among relevant pairs: {both}/{either} = {both / max(either, 1):.3f}")

        for qid, (qa, qb) in vectors.items():
            agree = sum(x == y for x, y in zip(qa, qb, strict=True)) / len(qa)
            kind = meta[qid]["kind"]
            flag = ""
            if kind == "unanswerable" and qb.count(2):
                flag = "  <- second annotator found direct answers"
            if kind == "answerable" and not qb.count(2):
                flag = "  <- second annotator found none"
            typer.echo(
                f"  {qid} {kind:12} agree={agree:.2f} "
                f"grade2 first/second={qa.count(2)}/{qb.count(2)}{flag}"
            )

        rows = find_disagreements(vectors)
        hard = [row for row in rows if row.severity == 2]
        typer.echo(f"  disagreements: {len(hard)} hard (2 vs 0), {len(rows) - len(hard)} soft")
        out = batches_dir / f"disagreements_batch_{tag}.txt"
        lines = [
            f"{row.question_id} [{row.review}] first={row.first} second={row.second} | "
            f"{texts[row.question_id.split('-')[0]].get(row.review, '')}"
            for row in rows
        ]
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        typer.echo(f"  all disagreements written to {out}")

        current = ""
        for row in hard[:max_print]:
            if row.question_id != current:
                current = row.question_id
                typer.echo(f"\n{current} | {meta[current]['text']}")
            text = texts[current.split("-")[0]].get(row.review, "")
            typer.echo(f"  [{row.review}] first={row.first} second={row.second} {text[:140]}")
        if len(hard) > max_print:
            typer.echo(f"  ... {len(hard) - max_print} more hard disagreements in the file")

    if all_first:
        typer.echo(
            f"\nall batches: {len(all_first)} pairs, kappa 0/1/2 = "
            f"{cohens_kappa(all_first, all_second):.3f}"
        )


if __name__ == "__main__":
    app()
