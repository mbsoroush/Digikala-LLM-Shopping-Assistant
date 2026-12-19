"""Pool for the five-intent routing round: the v1 pool plus the analytics queries.

The v1 annotation files are left untouched. The new pool is shuffled under new labels, and
the labeling file hides the construction intent and the source.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

V1 = Path("evals/golden/routing/annotation")
V2 = Path("evals/golden/routing/annotation_v2")
INTENTS_V2 = ("review_qa", "compare", "search", "analytics", "unsupported")


def main() -> None:
    old = json.loads((V1 / "pool_key.json").read_text("utf-8"))
    pool = {
        entry["id"]: {"text": entry["text"], "intent": entry["intent"], "source": entry["source"]}
        for entry in old.values()
    }
    paraphrases = json.loads(Path("evals/golden/analytics_paraphrases.json").read_text("utf-8"))
    conflicts = 0
    for values in paraphrases.values():
        text = " ".join(values[0].split())
        key = "route-" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
        if key in pool and pool[key]["intent"] != "analytics":
            conflicts += 1
        pool.setdefault(key, {"text": text, "intent": "analytics", "source": "golden_analytics"})

    keys = sorted(pool)
    random.Random(43).shuffle(keys)
    labeled = {f"B{number:03d}": {"id": key, **pool[key]} for number, key in enumerate(keys, 1)}
    V2.mkdir(parents=True, exist_ok=True)
    lines = [f"{label}: {entry['text']}" for label, entry in labeled.items()]
    (V2 / "queries_for_labeling.txt").write_text("\n".join(lines) + "\n", "utf-8")
    (V2 / "pool_key.json").write_text(json.dumps(labeled, ensure_ascii=False, indent=1), "utf-8")
    counts = Counter(entry["intent"] for entry in labeled.values())
    print(f"{len(labeled)} distinct queries: {dict(counts)}")
    print(f"analytics paraphrase equal to an older query under another intent: {conflicts}")


if __name__ == "__main__":
    main()
