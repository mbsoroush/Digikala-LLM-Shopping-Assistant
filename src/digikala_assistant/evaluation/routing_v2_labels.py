"""Compare the blind five-intent labels with the construction labels (read only)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from digikala_assistant.evaluation.routing_v2_pool import INTENTS_V2, V2


def kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[i] * cb[i] for i in INTENTS_V2) / (n * n)
    return (observed - expected) / (1 - expected)


def main() -> None:
    key = json.loads((Path(V2) / "pool_key.json").read_text("utf-8"))
    claude = json.loads((V2 / "label_claude.json").read_text("utf-8"))
    chatgpt = json.loads((V2 / "label_chatgpt.json").read_text("utf-8"))
    assert set(claude) == set(chatgpt) == set(key), "annotators must label every line"
    for name, labels in (("claude", claude), ("chatgpt", chatgpt)):
        bad = {v for v in labels.values() if v not in INTENTS_V2}
        assert not bad, f"{name} used unknown labels: {bad}"
    order = sorted(key)
    built = [key[x]["intent"] for x in order]
    a = [claude[x] for x in order]
    b = [chatgpt[x] for x in order]
    agree = sum(x == y for x, y in zip(a, b, strict=True))
    print(f"annotators agree {agree}/{len(order)}, kappa {kappa(a, b):.2f}")
    for name, labels in (("claude", a), ("chatgpt", b)):
        parts = []
        for intent in INTENTS_V2:
            rows = [x == y for x, y, z in zip(labels, built, built, strict=True) if z == intent]
            parts.append(f"{intent} {sum(rows)}/{len(rows)}")
        print(f"{name} matches construction:", ", ".join(parts))
    off = [x for x, c, p, q in zip(order, built, a, b, strict=True) if not c == p == q]
    print(f"\nitems where construction, claude and chatgpt do not all agree: {len(off)}")
    for label in off:
        entry = key[label]
        print(
            f"{label} built={entry['intent']} claude={claude[label]} chatgpt={chatgpt[label]}"
            f" | {entry['text'][:70]}"
        )


if __name__ == "__main__":
    main()
