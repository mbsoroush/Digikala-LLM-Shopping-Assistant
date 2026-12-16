"""Pool routing queries from the golden sets and generated examples for blind labeling.

Intent by construction: review_qa from the golden review questions, search from the search
queries (informal paraphrase where one exists), compare and unsupported from queries
written for those intents. The labeling file hides intent and source; the key file keeps
them. An item enters the router set only if the blind annotators agree with its label.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from digikala_assistant.evaluation.schema import load_items

SCRATCH = Path("evals/golden/routing/annotation")
INTENTS = ("review_qa", "compare", "search", "unsupported")


def main() -> None:
    pool: dict[str, dict[str, str]] = {}
    conflicts: list[str] = []

    def add(text: str, intent: str, source: str) -> None:
        text = " ".join(text.split())
        key = "route-" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
        if key in pool and pool[key]["intent"] != intent:
            conflicts.append(text)
        pool.setdefault(key, {"text": text, "intent": intent, "source": source})

    for item in load_items(Path("evals/golden/review_qa/golden_review_qa.jsonl")):
        add(item.query, "review_qa", "golden_review_qa")
    paraphrases = json.loads(Path("evals/golden/paraphrases.json").read_text("utf-8"))
    for item in load_items(Path("evals/golden/candidates/search.jsonl")):
        text = paraphrases[item.id][0] if item.id in paraphrases else item.query
        add(text, "search", "golden_search")
    for name in ("claude", "chatgpt"):
        data = json.loads((SCRATCH / f"gen_{name}.json").read_text("utf-8"))
        for intent in ("compare", "unsupported"):
            for text in data[intent]:
                add(text, intent, f"generated_{name}")

    keys = sorted(pool)
    random.Random(42).shuffle(keys)
    labeled = {f"L{number:03d}": {"id": key, **pool[key]} for number, key in enumerate(keys, 1)}
    lines = [f"{label}: {entry['text']}" for label, entry in labeled.items()]
    (SCRATCH / "queries_for_labeling.txt").write_text("\n".join(lines) + "\n", "utf-8")
    (SCRATCH / "pool_key.json").write_text(
        json.dumps(labeled, ensure_ascii=False, indent=1), "utf-8"
    )
    counts = {i: sum(e["intent"] == i for e in labeled.values()) for i in INTENTS}
    print(f"{len(labeled)} distinct queries by construction: {counts}")
    print(f"same text under two intents (kept first): {len(conflicts)}")


if __name__ == "__main__":
    main()
