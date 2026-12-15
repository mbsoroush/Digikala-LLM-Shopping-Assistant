"""Score claim-level faithfulness from two blind annotators."""

import json
import math
from collections import Counter
from pathlib import Path

DIR = Path("scratch/faithfulness")
RESULTS = Path("evals/results")


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p, z = k / n, 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[g] * cb[g] for g in (0, 1, 2)) / (n * n)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def main() -> None:
    key = json.loads((DIR / "key.json").read_text("utf-8"))
    claude = json.loads((DIR / "faith_claude.json").read_text("utf-8"))
    chatgpt = json.loads((DIR / "faith_chatgpt.json").read_text("utf-8"))
    assert set(claude) == set(chatgpt) == set(key), "annotators must grade every claim"
    labels = sorted(key)
    a = [int(claude[x]) for x in labels]
    b = [int(chatgpt[x]) for x in labels]
    agreement = sum(x == y for x, y in zip(a, b, strict=True)) / len(a)
    print(f"claims {len(labels)}, exact agreement {agreement:.2f}, kappa {kappa(a, b):.2f}")
    hard = [x for x, p, q in zip(labels, a, b, strict=True) if abs(p - q) == 2]
    print("hard disagreements (2 vs 0), need adjudication:", hard or "none")
    merged = {x: min(p, q) for x, p, q in zip(labels, a, b, strict=True)}
    summary = {}
    print("\nlower-grade merge, per source (a claim written by two sources counts for both):")
    for source in sorted({s for v in key.values() for s in v["sources"]}):
        grades = [merged[x] for x in labels if source in key[x]["sources"]]
        n = len(grades)
        full, some = grades.count(2), n - grades.count(0)
        lo, hi = wilson(full, n)
        print(
            f"  {source}: n={n} supported {full}/{n} = {full / n:.2f} [{lo:.2f}, {hi:.2f}]"
            f", at least partly {some}/{n}, unsupported {grades.count(0)}"
        )
        summary[source] = {
            "n": n,
            "supported": full,
            "partly_or_better": some,
            "unsupported": grades.count(0),
            "wilson95_supported": [lo, hi],
        }
    print("\nunanswerable questions answered anyway (sanity check):")
    for x in labels:
        if not key[x]["answerable"]:
            print(f"  {x} {key[x]['question_id']} {key[x]['sources']} merged={merged[x]}")
    out = {"kappa": kappa(a, b), "merge": "lower grade", "per_source": summary}
    (RESULTS / "faithfulness_dev.json").write_text(json.dumps(out, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
