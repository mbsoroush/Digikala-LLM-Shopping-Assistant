"""Export generated claims with their cited reviews for blind faithfulness grading."""

import json
import random
from pathlib import Path

import duckdb

from digikala_assistant.evaluation.dense_retrieval import product_chunks
from digikala_assistant.evaluation.generation_eval import load_items, review_qa_splits
from digikala_assistant.generation.grounded import MAX_REVIEW_CHARS

GOLDEN = Path("evals/golden/review_qa/golden_review_qa.jsonl")
SAMPLE = Path("data/splits/index_sample.parquet")
RESULTS = Path("evals/results")
OUT = Path("scratch/faithfulness")
SOURCES = {
    "gemma3-4b_v1": RESULTS / "generation_dev_gemma3-4b.jsonl",
    "gemma3-4b_v2": RESULTS / "generation_dev_gemma3-4b_review_qa_v2.jsonl",
    "gemma4-12b_v1": RESULTS / "generation_dev_gemma4-12b_kaggle.jsonl",
}


def flatten(text: str) -> str:
    flat = " | ".join(part.strip() for part in text.split("\n") if part.strip())
    return flat if len(flat) <= MAX_REVIEW_CHARS else flat[: MAX_REVIEW_CHARS - 1] + "…"


def main() -> None:
    all_items = load_items(GOLDEN)
    splits = review_qa_splits(all_items)
    dev = {i.id: i for i in all_items if splits[i.id] == "dev"}
    products = sorted({i.product_ids[0] for i in dev.values()})
    chunks = product_chunks(duckdb.connect(), SAMPLE, products)
    text = {c.comment_id: flatten(c.text) for part in chunks.values() for c in part if c.part == 0}

    found: dict[tuple, dict] = {}
    for source, path in SOURCES.items():
        for line in path.read_text("utf-8").strip().split("\n"):
            record = json.loads(line)
            if record["mode"] != "hybrid" or not record["claims"]:
                continue
            for claim in record["claims"]:
                ids = [
                    record["context_comment_ids"][n - 1]
                    for n in claim["review_ids"]
                    if 1 <= n <= len(record["context_comment_ids"])
                ]
                key = (record["id"], claim["text"], tuple(sorted(set(ids))))
                entry = found.setdefault(key, {"sources": []})
                entry["sources"].append(source)

    keys = sorted(found)
    random.Random(42).shuffle(keys)
    blocks, answer_key = [], {}
    for number, key in enumerate(keys, start=1):
        qid, claim_text, ids = key
        label = f"F{number:03d}"
        reviews = [f"[{i}] {text[cid]}" for i, cid in enumerate(ids, start=1)]
        blocks.append(
            "\n".join(
                [
                    f"### {label}",
                    f"Question: {dev[qid].query}",
                    f"Claim: {claim_text}",
                    "Cited reviews:",
                    *reviews,
                    "",
                ]
            )
        )
        answer_key[label] = {
            "question_id": qid,
            "answerable": dev[qid].reference_answer["answerable"],
            "sources": found[key]["sources"],
        }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "claims_for_judging.txt").write_text("\n".join(blocks), "utf-8")
    (OUT / "key.json").write_text(json.dumps(answer_key, ensure_ascii=False, indent=1), "utf-8")
    total = {s: sum(s in v["sources"] for v in answer_key.values()) for s in SOURCES}
    print(f"{len(keys)} distinct claims; per source: {total}")


if __name__ == "__main__":
    main()
