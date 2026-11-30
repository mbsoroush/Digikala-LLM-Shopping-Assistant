import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from digikala_assistant.data.sampling import build_classifier_splits, build_index_sample


def _review(cid, pid, label="recommended", text_hash=None, body_chars=50, likes=0, copies=1):
    return {
        "comment_id": cid,
        "product_id": pid,
        "title": "t",
        "body": "x" * body_chars,
        "advantages": None,
        "disadvantages": None,
        "rating": 5.0,
        "recommendation": label,
        "is_buyer": True,
        "likes": likes,
        "dislikes": 0,
        "jalali_year": 1401,
        "jalali_month": 1,
        "body_chars": body_chars,
        "evidence_chars": body_chars,
        "text_hash": cid if text_hash is None else text_hash,
        "body_copies": copies,
        "is_first_in_product": True,
    }


def _write_reviews(path, rows):
    columns = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        if key in ("advantages", "disadvantages"):
            columns[key] = pa.array(values, pa.list_(pa.string()))
        else:
            columns[key] = pa.array(values)
    pq.write_table(pa.table(columns), path)


def _write_products(path, entries):
    pq.write_table(
        pa.table(
            {
                "product_id": pa.array([e[0] for e in entries], pa.int64()),
                "vertical": pa.array([e[1] for e in entries], pa.string()),
                "is_fake": pa.array([e[2] for e in entries], pa.bool_()),
            }
        ),
        path,
    )


def _one(con, sql):
    return con.execute(sql).fetchone()[0]


def test_classifier_splits(tmp_path):
    con = duckdb.connect()
    reviews, products = tmp_path / "r.parquet", tmp_path / "p.parquet"
    out, out2 = tmp_path / "o.parquet", tmp_path / "o2.parquet"
    rows = []
    for pid in range(1, 41):
        rows.append(_review(pid * 10, pid))
        rows.append(_review(pid * 10 + 1, pid, text_hash=999))
    _write_reviews(reviews, rows)
    _write_products(products, [(pid, "v", False) for pid in range(1, 41)])

    stats = build_classifier_splits(
        con, reviews, products, out, seed=7, val_frac=0.25, test_frac=0.25, train_cap=5
    )

    multi = f"SELECT product_id FROM '{out}' GROUP BY 1 HAVING count(DISTINCT split) > 1"
    assert _one(con, f"SELECT count(*) FROM ({multi})") == 0
    sizes = dict(
        con.execute(f"SELECT split, count(DISTINCT product_id) FROM '{out}' GROUP BY 1").fetchall()
    )
    assert sizes == {"train": 20, "val": 10, "test": 10}
    shared_in_train = f"SELECT count(*) FROM '{out}' WHERE split='train' AND text_hash=999 AND keep"
    assert _one(con, shared_in_train) == 0
    assert _one(con, f"SELECT count(*) FROM '{out}' WHERE split='train' AND keep") == 20
    unique_shared = (
        f"SELECT count(*) FROM '{out}' WHERE split='test' AND text_hash=999 AND unique_in_split"
    )
    assert _one(con, unique_shared) == 1
    assert stats["train_kept"] == 20
    assert stats["test_rows"] == 20

    build_classifier_splits(
        con, reviews, products, out2, seed=7, val_frac=0.25, test_frac=0.25, train_cap=5
    )
    query = "SELECT DISTINCT product_id, split FROM '{}' ORDER BY 1"
    assert con.execute(query.format(out)).fetchall() == con.execute(query.format(out2)).fetchall()


def test_train_cap(tmp_path):
    con = duckdb.connect()
    reviews, products, out = tmp_path / "r.parquet", tmp_path / "p.parquet", tmp_path / "o.parquet"
    _write_reviews(reviews, [_review(pid, pid, text_hash=999) for pid in range(1, 21)])
    _write_products(products, [(pid, "v", False) for pid in range(1, 21)])

    stats = build_classifier_splits(
        con, reviews, products, out, seed=1, val_frac=0.0, test_frac=0.0, train_cap=5
    )

    assert stats["train_rows"] == 20
    assert stats["train_kept"] == 5


def test_index_sample(tmp_path):
    con = duckdb.connect()
    reviews, products, out = tmp_path / "r.parquet", tmp_path / "p.parquet", tmp_path / "o.parquet"
    rows = []
    cid = 0
    for pid in range(1, 9):
        for likes in range(2 if pid == 7 else 6):
            cid += 1
            rows.append(_review(cid, pid, likes=likes))
    _write_reviews(reviews, rows)
    _write_products(products, [(pid, "v1", pid == 8) for pid in range(1, 9)])

    stats = build_index_sample(
        con,
        reviews,
        products,
        out,
        seed=1,
        min_chars=30,
        min_reviews=5,
        products_per_vertical=3,
        max_per_product=4,
        max_body_copies=20,
        exclude_fake=True,
    )

    per_product = con.execute(
        f"SELECT product_id, count(*), max(likes), min(likes) FROM '{out}' GROUP BY 1"
    ).fetchall()
    ids = {row[0] for row in per_product}
    assert len(ids) == 3 and ids <= {1, 2, 3, 4, 5, 6}
    assert all(row[1:] == (4, 5, 2) for row in per_product)
    assert stats["products"] == 3 and stats["reviews"] == 12
