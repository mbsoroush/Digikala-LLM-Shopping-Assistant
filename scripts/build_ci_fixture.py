"""Write the small review fixture that CI uses to recompute one retrieval metric.

The fixture holds every indexed review of the 12 products in the golden review-QA set, so
CI needs no data download. Source: public Digikala reviews
(dataset RadeAI/Digikala_comments_products, declared MIT on its dataset card).
"""

import json
from pathlib import Path

import duckdb

GOLDEN = Path("evals/golden/review_qa/golden_review_qa.jsonl")
SAMPLE = Path("data/splits/index_sample.parquet")
OUT = Path("evals/ci/review_qa_reviews.json")
COLUMNS = (
    "comment_id, product_id, title, body, advantages, disadvantages, rating, recommendation, likes"
)

rows = [json.loads(line) for line in GOLDEN.read_text("utf-8").splitlines()]
ids = sorted({row["product_ids"][0] for row in rows})
found = (
    duckdb.connect()
    .execute(
        f"SELECT {COLUMNS} FROM read_parquet('{SAMPLE}') "
        f"WHERE product_id IN ({', '.join(map(str, ids))}) ORDER BY comment_id"
    )
    .fetchall()
)
payload = {"columns": [name.strip() for name in COLUMNS.split(",")], "rows": found}
OUT.write_text(
    json.dumps(payload, ensure_ascii=False, default=float, separators=(",", ":")), "utf-8"
)
print(f"{len(ids)} products, {len(found)} reviews, {OUT.stat().st_size // 1024} KB -> {OUT}")
