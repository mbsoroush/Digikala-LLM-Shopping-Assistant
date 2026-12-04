"""Verification workflow for candidate golden items (pure logic, no UI).

A human rewrites the draft query and confirms or trims the gold products. The decision
is stamped into the item's provenance. Rejected ids are stored so a rejected candidate
is never shown again.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from digikala_assistant.evaluation.schema import GoldenItem, Provenance, Task


def load_pending(
    candidates: Sequence[GoldenItem],
    verified: Iterable[GoldenItem],
    rejected_ids: Iterable[str],
) -> list[GoldenItem]:
    done = {item.id for item in verified} | set(rejected_ids)
    return [item for item in candidates if item.id not in done]


def verify_item(
    item: GoldenItem,
    *,
    annotator: str,
    query: str | None = None,
    relevant_products: Sequence[int] | None = None,
    now: datetime | None = None,
) -> GoldenItem:
    if not annotator.strip():
        raise ValueError("annotator name is required")
    if relevant_products is not None and item.task is Task.ANALYTICS:
        raise ValueError("analytics gold is computed from the data and cannot be edited")
    new_query = (query if query is not None else item.query).strip()
    products = item.relevant_products if relevant_products is None else list(relevant_products)
    if item.task is Task.SEARCH and not products:
        raise ValueError("search items need at least one relevant product")
    stamp = (now or datetime.now(UTC)).isoformat(timespec="seconds")
    provenance = Provenance(
        source="human" if new_query != item.query else item.provenance.source,
        generator=item.provenance.generator,
        verified_by=annotator.strip(),
        verified_at=stamp,
    )
    return GoldenItem.model_validate(
        {
            **item.model_dump(),
            "query": new_query,
            "relevant_products": products,
            "provenance": provenance.model_dump(),
        }
    )


def load_rejected(path: Path) -> list[str]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def save_rejected(ids: Iterable[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sorted(set(ids)), indent=2) + "\n", encoding="utf-8")
