"""Build the five-intent routing set from the pooled queries and the blind v2 labels.

Final label: the annotators' label when both agree, otherwise the construction label with
the item flagged "split". Items whose final label differs from the construction label are
marked relabeled. Split by hash within each final intent: the first half is test, which
stays frozen until the final comparison.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from digikala_assistant.evaluation.routing_v2_pool import INTENTS_V2, V2

OUT = Path("evals/golden/routing/routing_v2.jsonl")


def main() -> None:
    key = json.loads((V2 / "pool_key.json").read_text("utf-8"))
    claude = json.loads((V2 / "label_claude.json").read_text("utf-8"))
    chatgpt = json.loads((V2 / "label_chatgpt.json").read_text("utf-8"))
    rows = []
    for label, entry in key.items():
        agreed = claude[label] == chatgpt[label]
        final = claude[label] if agreed else entry["intent"]
        rows.append(
            {
                "id": entry["id"],
                "query": entry["text"],
                "intent": final,
                "construction": entry["intent"],
                "source": entry["source"],
                "annotators": "unanimous" if agreed else "split",
                "relabeled": final != entry["intent"],
            }
        )
    for intent in INTENTS_V2:
        part = sorted(
            (r for r in rows if r["intent"] == intent),
            key=lambda r: hashlib.sha256(f"routing-{r['id']}".encode()).hexdigest(),
        )
        cut = round(len(part) / 2)
        for position, row in enumerate(part):
            row["split"] = "test" if position < cut else "dev"
    rows.sort(key=lambda r: r["id"])
    OUT.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(rows)} items to {OUT}")
    for split in ("dev", "test"):
        counts = Counter(r["intent"] for r in rows if r["split"] == split)
        print(f"  {split}: {sum(counts.values())} {dict(counts)}")
    relabeled = [r for r in rows if r["relabeled"]]
    halves = Counter(r["split"] for r in relabeled)
    print(
        f"relabeled: {len(relabeled)} {dict(halves)}; split annotators: "
        f"{sum(r['annotators'] == 'split' for r in rows)}"
    )


if __name__ == "__main__":
    main()
