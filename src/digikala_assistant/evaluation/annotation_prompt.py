"""Build a self-contained prompt for a second annotator from a label file and its batch.

Only the questions are copied from the first annotator's file. Grades and reasons are
never included, so the second annotator stays independent.
"""

from __future__ import annotations

import json
from pathlib import Path

import typer

app = typer.Typer(add_completion=False)

INSTRUCTIONS = """\
You are annotating relevance for a Persian product-review search system.

You will receive 6 product blocks. Each block starts with a line
"### B{batch}Pn | vertical | category | title" followed by numbered reviews like "[12] text".

For each product there are 3 questions listed below. For every review of that product, judge
it against every question of that product, using ONLY the text visible in the review (no
outside knowledge):
  2 = the review contains information that directly answers the question (including negative
      or contradicting information)
  1 = the review is related to the question but only indirectly
  0 = irrelevant
Some questions may have no review that answers them; that is fine, give no 2s then.
Reviews ending with "…" were cut off; judge the visible part.

Reply with JSON only, no commentary, in exactly this shape. List only reviews graded 2 and 1;
unlisted reviews count as 0:
{"B{batch}P1": {"Q1": {"grade2": [..], "grade1": [..]}, "Q2": {...}, "Q3": {...}},
 "B{batch}P2": {...}, ...}
"""


def question_lines(labels: dict) -> list[str]:
    return [
        f"{question['id']}: {question['text']}"
        for entry in labels["products"].values()
        for question in entry["questions"]
    ]


def build_prompt(labels: dict, batch_text: str) -> str:
    instructions = INSTRUCTIONS.replace("{batch}", str(labels["batch"]))
    parts = [instructions, "Questions:", *question_lines(labels), "", "Review blocks:", ""]
    return "\n".join(parts) + "\n" + batch_text


@app.command()
def main(
    labels_dir: Path = Path("evals/golden/review_qa"),
    batches_dir: Path = Path("scratch/qa_batches"),
    batches: str = "1,2",
) -> None:
    for number in [int(part) for part in batches.split(",") if part.strip()]:
        labels = json.loads(
            (labels_dir / f"labels_batch_{number:02d}.json").read_text(encoding="utf-8")
        )
        batch_text = (batches_dir / f"batch_{number:02d}.txt").read_text(encoding="utf-8")
        prompt = build_prompt(labels, batch_text)
        out = batches_dir / f"annotator2_prompt_{number:02d}.txt"
        out.write_text(prompt, encoding="utf-8")
        typer.echo(f"batch {number}: wrote {out} ({len(prompt):,} characters)")


if __name__ == "__main__":
    app()
