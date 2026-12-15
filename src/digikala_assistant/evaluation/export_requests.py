"""Export the dev review-QA requests, with v1's contexts, to run on another machine."""

import json
from pathlib import Path

import duckdb

from digikala_assistant.evaluation.dense_retrieval import product_chunks
from digikala_assistant.evaluation.generation_eval import load_items, review_qa_splits
from digikala_assistant.generation.grounded import (
    MAX_TOKENS,
    RESPONSE_SCHEMA,
    build_messages,
    load_prompt,
)
from digikala_assistant.llm.ollama import OllamaClient

GOLDEN = Path("evals/golden/review_qa/golden_review_qa.jsonl")
SAMPLE = Path("data/splits/index_sample.parquet")
V1 = Path("evals/results/generation_dev_gemma3-4b.jsonl")
OUT = Path("scratch/kaggle/qa_requests.jsonl")


def main() -> None:
    all_items = load_items(GOLDEN)
    splits = review_qa_splits(all_items)
    items = sorted((i for i in all_items if splits[i.id] == "dev"), key=lambda i: i.id)
    records = [json.loads(line) for line in V1.read_text("utf-8").strip().split("\n")]
    contexts = {r["id"]: r["context_comment_ids"] for r in records if r["mode"] == "hybrid"}
    products = sorted({i.product_ids[0] for i in items})
    chunks = product_chunks(duckdb.connect(), SAMPLE, products)
    text = {c.comment_id: c.text for part in chunks.values() for c in part if c.part == 0}
    client = OllamaClient("unset", response_schema=RESPONSE_SCHEMA, num_ctx=4096)
    prompt = load_prompt("review_qa_v1")
    lines = []
    for item in items:
        context = [(cid, text[cid]) for cid in contexts[item.id]]
        messages = build_messages(item.query, context, prompt)
        payload = client._payload(messages, 0.0, MAX_TOKENS, False)
        lines.append(json.dumps({"id": item.id, "payload": payload}, ensure_ascii=False))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", "utf-8")
    print(f"wrote {len(lines)} requests to {OUT}")


if __name__ == "__main__":
    main()
