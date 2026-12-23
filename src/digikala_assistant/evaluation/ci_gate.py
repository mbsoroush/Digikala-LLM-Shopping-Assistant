"""Evaluation gate: what CI can verify without data or models.

The manifest records the size and the frozen test split of every golden set, fingerprints of
every prompt, few-shot example and output schema, the evaluation settings, and one retrieval
number recomputed from a small committed fixture. Tests compare the current state with the
committed manifest, so changing any of them is a visible, deliberate act.

Update after an intended change:
    uv run python -m digikala_assistant.evaluation.ci_gate --update
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from digikala_assistant.analytics import extract as analytics_extract
from digikala_assistant.evaluation import extraction_llm
from digikala_assistant.evaluation.candidates import (
    CHEAP_MAX_PERCENTILE,
    MIN_LABELED,
    RATE_LEVELS,
)
from digikala_assistant.evaluation.metrics import ndcg_at_k
from digikala_assistant.evaluation.review_qa_import import review_qa_splits
from digikala_assistant.evaluation.review_retrieval import run_config
from digikala_assistant.evaluation.schema import assign_split, load_items
from digikala_assistant.generation import aspect, grounded
from digikala_assistant.graph import router
from digikala_assistant.retrieval.reviews import ReviewIndex, chunks_from_rows
from digikala_assistant.search.product_search import RATE_FOR

ROOT = Path(__file__).resolve().parents[3]
GOLDEN = ROOT / "evals" / "golden"
FIXTURE = ROOT / "evals" / "ci" / "review_qa_reviews.json"
MANIFEST = ROOT / "evals" / "ci" / "manifest.json"


def ids_hash(ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def object_hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def split_summary(ids_by_split: dict[str, list[str]]) -> dict[str, Any]:
    return {
        "total": sum(len(ids) for ids in ids_by_split.values()),
        "dev": len(ids_by_split["dev"]),
        "test": len(ids_by_split["test"]),
        "test_ids_sha256": ids_hash(ids_by_split["test"]),
    }


def _by_hash_split(ids: Iterable[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {"dev": [], "test": []}
    for item_id in ids:
        groups[assign_split(item_id)].append(item_id)
    return groups


def golden_summary() -> dict[str, Any]:
    review_items = load_items(GOLDEN / "review_qa" / "golden_review_qa.jsonl")
    qa_splits = review_qa_splits(review_items)
    qa_groups: dict[str, list[str]] = {"dev": [], "test": []}
    for item in review_items:
        qa_groups[qa_splits[item.id]].append(item.id)

    search = load_items(GOLDEN / "candidates" / "search.jsonl")
    analytics = load_items(GOLDEN / "candidates" / "analytics.jsonl")
    hard = json.loads((GOLDEN / "hard_extraction.json").read_text("utf-8"))
    routing_lines = (GOLDEN / "routing" / "routing_v2.jsonl").read_text("utf-8").splitlines()
    routing = [json.loads(line) for line in routing_lines]
    routing_groups: dict[str, list[str]] = {"dev": [], "test": []}
    for row in routing:
        routing_groups[row["split"]].append(row["id"])

    return {
        "review_qa": split_summary(qa_groups),
        "search": split_summary(_by_hash_split(item.id for item in search)),
        "analytics": split_summary(_by_hash_split(item.id for item in analytics)),
        "hard_extraction": split_summary(_by_hash_split(item["id"] for item in hard)),
        "routing": split_summary(routing_groups),
        "ci_fixture_sha256": object_hash(json.loads(FIXTURE.read_text("utf-8"))),
    }


def prompt_fingerprints() -> dict[str, str]:
    prints = {
        f"file:{path.name}": hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((ROOT / "prompts").glob("*.txt"))
    }
    prints["router"] = object_hash([router.SYSTEM, router.EXAMPLES, router.ROUTER_SCHEMA])
    prints["analytics_extract"] = object_hash(
        [
            analytics_extract.SYSTEM,
            analytics_extract.EXAMPLES,
            analytics_extract.AnalyticsRequest.model_json_schema(),
        ]
    )
    prints["aspect"] = object_hash([aspect.SYSTEM, aspect.EXAMPLES])
    prints["extraction"] = object_hash(
        [
            extraction_llm.SYSTEM_FREE,
            extraction_llm.SYSTEM_CHOOSE,
            extraction_llm.EXAMPLES_FREE,
            extraction_llm.EXAMPLES_CHOOSE,
        ]
    )
    prints["grounded_schema"] = object_hash(grounded.RESPONSE_SCHEMA)
    return prints


def settings() -> dict[str, Any]:
    return {
        "generation": {
            "prompt_version": grounded.PROMPT_VERSION,
            "max_review_chars": grounded.MAX_REVIEW_CHARS,
            "max_tokens": grounded.MAX_TOKENS,
        },
        "search": {
            "min_labeled_reviews": MIN_LABELED,
            "cheap_max_percentile": CHEAP_MAX_PERCENTILE,
            "rate_levels": list(RATE_LEVELS),
            "rate_for": dict(RATE_FOR),
        },
    }


def bm25_ndcg5() -> float:
    golden = load_items(GOLDEN / "review_qa" / "golden_review_qa.jsonl")
    splits = review_qa_splits(golden)
    dev = [
        item for item in golden if splits[item.id] == "dev" and item.reference_answer["answerable"]
    ]
    fixture = json.loads(FIXTURE.read_text("utf-8"))
    index = ReviewIndex().fit_chunks(chunks_from_rows(tuple(row) for row in fixture["rows"]))
    run = run_config(index, dev, 0.0, 10)
    scores = [
        ndcg_at_k(run[item.id], {j.comment_id: j.grade for j in item.relevant_reviews}, 5)
        for item in dev
    ]
    return sum(scores) / len(scores)


def compute_manifest() -> dict[str, Any]:
    return {
        "golden": golden_summary(),
        "prompts": prompt_fingerprints(),
        "settings": settings(),
        "bm25_ndcg5_fixture": round(bm25_ndcg5(), 4),
    }


def main() -> None:
    manifest = compute_manifest()
    text = json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if "--update" in sys.argv:
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(text, encoding="utf-8")
        print(f"wrote {MANIFEST}")
    else:
        print(text)


if __name__ == "__main__":
    main()
