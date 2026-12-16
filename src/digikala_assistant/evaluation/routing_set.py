"""Build the routing evaluation set from the pooled queries and the blind labels.

The label is the construction label. Items where the two blind annotators did not both
agree with it are kept and flagged "split", so scores can be reported with and without
them. The dev/test split is stratified by intent: within each intent, queries are ranked
by a hash and the first half is test, which stays frozen until the final comparison.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from digikala_assistant.evaluation.routing_labels import INTENTS

SCRATCH = Path("evals/golden/routing/annotation")
GOLDEN_QA = Path("evals/golden/review_qa/golden_review_qa.jsonl")
OUT = Path("evals/golden/routing/routing.jsonl")


def main() -> None:
    key = json.loads((SCRATCH / "pool_key.json").read_text("utf-8"))
    claude = json.loads((SCRATCH / "label_claude.json").read_text("utf-8"))
    chatgpt = json.loads((SCRATCH / "label_chatgpt.json").read_text("utf-8"))
    answerable = {}
    for line in GOLDEN_QA.read_text("utf-8").strip().split("\n"):
        item = json.loads(line)
        answerable[" ".join(item["query"].split())] = item["reference_answer"]["answerable"]

    rows = []
    for label, entry in key.items():
        agreed = claude[label] == entry["intent"] == chatgpt[label]
        rows.append(
            {
                "id": entry["id"],
                "query": entry["text"],
                "intent": entry["intent"],
                "source": entry["source"],
                "annotators": "unanimous" if agreed else "split",
            }
        )
    for intent in INTENTS:
        part = sorted(
            (r for r in rows if r["intent"] == intent),
            key=lambda r: hashlib.sha256(f"routing-{r['id']}".encode()).hexdigest(),
        )
        cut = round(len(part) / 2)
        for position, row in enumerate(part):
            row["split"] = "test" if position < cut else "dev"
    rows.sort(key=lambda r: r["id"])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(rows)} items to {OUT}")
    for split in ("dev", "test"):
        counts = Counter(r["intent"] for r in rows if r["split"] == split)
        print(f"  {split}: {sum(counts.values())} {dict(counts)}")
    flagged = [r for r in rows if r["annotators"] == "split"]
    print(
        f"split-annotator items: {len(flagged)}, unanswerable golden questions among them: "
        f"{sum(answerable.get(r['query']) is False for r in flagged)}"
    )


if __name__ == "__main__":
    main()
