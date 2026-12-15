"""Score replies produced elsewhere for the exported dev review-QA requests."""

import json
import math
from pathlib import Path

from digikala_assistant.evaluation.generation_eval import (
    load_items,
    print_summary,
    record,
    review_qa_splits,
    score_generations,
    timing_summary,
)
from digikala_assistant.generation.grounded import Generation, verify

GOLDEN = Path("evals/golden/review_qa/golden_review_qa.jsonl")
RESULTS = Path("evals/results")


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").strip().split("\n")]


def main() -> None:
    all_items = load_items(GOLDEN)
    splits = review_qa_splits(all_items)
    items = sorted((i for i in all_items if splits[i.id] == "dev"), key=lambda i: i.id)
    v1 = {
        r["id"]: r
        for r in rows(RESULTS / "generation_dev_gemma3-4b.jsonl")
        if r["mode"] == "hybrid"
    }
    for path in sorted(Path("scratch/kaggle").glob("replies_*.jsonl")):
        model = path.stem.removeprefix("replies_")
        replies = {r["id"]: r for r in rows(path)}
        generations = []
        for item in items:
            reply = replies[item.id]
            data = reply["response"]
            ids = tuple(v1[item.id]["context_comment_ids"])
            answer, verdict = verify(data["message"]["content"], len(ids))
            generations.append(
                Generation(
                    data["message"]["content"],
                    answer,
                    verdict,
                    ids,
                    reply["latency_s"],
                    data.get("prompt_eval_count", 0),
                    data.get("eval_count", 0),
                )
            )
        pairs = list(zip(items, generations, strict=True))
        stats = score_generations(pairs)
        timing = timing_summary(generations)
        print_summary(model, stats, timing)
        same = sum(
            g.answer is not None and g.answer.abstain == v1[i.id]["abstain"] for i, g in pairs
        )
        print(f"  same abstain decision as v1 on the Mac: {same}/{len(pairs)}")
        scores = {
            k: None if isinstance(v, float) and math.isnan(v) else v for k, v in stats.items()
        }
        stem = f"generation_dev_{model}_kaggle"
        summary = {"model": model, "prompt": "review_qa_v1", "scores": scores, "timing": timing}
        (RESULTS / f"{stem}.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
        top = {i.id: v1[i.id]["dense_top_similarity"] for i in items}
        lines = [json.dumps(record("hybrid", i, g, top), ensure_ascii=False) for i, g in pairs]
        (RESULTS / f"{stem}.jsonl").write_text("\n".join(lines) + "\n", "utf-8")


if __name__ == "__main__":
    main()
