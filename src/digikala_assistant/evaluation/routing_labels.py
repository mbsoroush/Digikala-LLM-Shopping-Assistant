"""Compare blind intent labels from two annotators with the construction labels."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

SCRATCH = Path("evals/golden/routing/annotation")
INTENTS = ("review_qa", "compare", "search", "unsupported")


def kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[i] * cb[i] for i in INTENTS) / (n * n)
    return (observed - expected) / (1 - expected)


def main() -> None:
    key = json.loads((SCRATCH / "pool_key.json").read_text("utf-8"))
    claude = json.loads((SCRATCH / "label_claude.json").read_text("utf-8"))
    chatgpt = json.loads((SCRATCH / "label_chatgpt.json").read_text("utf-8"))
    assert set(claude) == set(chatgpt) == set(key), "annotators must label every line"
    for name, labels in (("claude", claude), ("chatgpt", chatgpt)):
        bad = {v for v in labels.values() if v not in INTENTS}
        assert not bad, f"{name} used unknown labels: {bad}"
    order = sorted(key)
    built = [key[x]["intent"] for x in order]
    a = [claude[x] for x in order]
    b = [chatgpt[x] for x in order]
    print(
        f"annotators agree {sum(x == y for x, y in zip(a, b, strict=True))}/{len(order)}, "
        f"kappa {kappa(a, b):.2f}"
    )
    for name, labels in (("claude", a), ("chatgpt", b)):
        print(f"{name} matches construction:", end=" ")
        parts = []
        for intent in INTENTS:
            rows = [x == y for x, y, z in zip(labels, built, built, strict=True) if z == intent]
            parts.append(f"{intent} {sum(rows)}/{len(rows)}")
        print(", ".join(parts))
    mismatches = [x for x, c, p, q in zip(order, built, a, b, strict=True) if not c == p == q]
    print(f"\nitems where construction, claude and chatgpt do not all agree: {len(mismatches)}")
    for label in mismatches:
        entry = key[label]
        print(
            f"{label} built={entry['intent']} claude={claude[label]} chatgpt={chatgpt[label]} "
            f"| {entry['text'][:80]}"
        )


if __name__ == "__main__":
    main()
