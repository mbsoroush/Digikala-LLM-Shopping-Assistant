"""Golden evaluation set: schema, deterministic splitting, and JSONL storage.

The golden set is versioned in the repository as JSONL. Every item records how it
was produced and who verified it, so the evaluation can be audited.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Task(StrEnum):
    SEARCH = "search"
    REVIEW_QA = "review_qa"
    COMPARE = "compare"
    ANALYTICS = "analytics"


class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Literal["human", "llm_paraphrase", "llm_annotated", "template"]
    generator: str | None = None
    verified_by: str | None = None
    verified_at: str | None = None


class ReviewJudgment(BaseModel):
    """Relevance of one review to one query: 0 none, 1 partial, 2 full."""

    model_config = ConfigDict(extra="forbid")

    comment_id: int
    grade: int = Field(ge=0, le=2)


class GoldenItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    task: Task
    query: str = Field(min_length=3)
    product_ids: list[int] = Field(default_factory=list)
    relevant_reviews: list[ReviewJudgment] = Field(default_factory=list)
    relevant_products: list[int] = Field(default_factory=list)
    structured_intent: dict[str, Any] | None = None
    reference_answer: dict[str, Any] | None = None
    reference_notes: str | None = None
    provenance: Provenance

    @model_validator(mode="after")
    def _check_task_fields(self) -> GoldenItem:
        if self.task is Task.REVIEW_QA and len(self.product_ids) != 1:
            raise ValueError("review_qa items need exactly one product id")
        if self.task is Task.COMPARE and len(self.product_ids) < 2:
            raise ValueError("compare items need at least two product ids")
        comment_ids = [judgment.comment_id for judgment in self.relevant_reviews]
        if len(comment_ids) != len(set(comment_ids)):
            raise ValueError("duplicate comment ids in relevant_reviews")
        return self


def assign_split(item_id: str, test_frac: float = 0.5) -> Literal["dev", "test"]:
    """Deterministic dev/test assignment from a hash of the item id."""
    digest = hashlib.sha256(item_id.encode("utf-8")).digest()
    fraction = int.from_bytes(digest[:8], "big") / 2**64
    return "test" if fraction < test_frac else "dev"


def review_qrels(items: Iterable[GoldenItem]) -> dict[str, dict[int, int]]:
    """Map item id to {comment_id: grade}, the format the metrics expect."""
    return {
        item.id: {judgment.comment_id: judgment.grade for judgment in item.relevant_reviews}
        for item in items
    }


def load_items(path: Path) -> list[GoldenItem]:
    items: list[GoldenItem] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = GoldenItem.model_validate_json(line)
        if item.id in seen:
            raise ValueError(f"duplicate item id {item.id!r} on line {line_number}")
        seen.add(item.id)
        items.append(item)
    return items


def save_items(items: Iterable[GoldenItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [item.model_dump_json() for item in sorted(items, key=lambda item: item.id)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
