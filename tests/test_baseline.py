import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from digikala_assistant.classifier.baseline import (
    evaluate,
    fit_model,
    fit_vectorizer,
    load_split,
    majority_label,
)

LABELS = ["recommended", "not_recommended", "no_idea"]


def test_evaluate_perfect_prediction():
    metrics = evaluate(LABELS, LABELS)
    assert metrics["macro_f1"] == 1.0
    assert metrics["confusion"] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def test_majority_baseline_has_low_macro_f1():
    labels = pd.Series(["recommended", "recommended", "not_recommended", "no_idea"])
    label = majority_label(labels)
    assert label == "recommended"
    metrics = evaluate(labels, [label] * len(labels))
    assert metrics["macro_f1"] == pytest.approx(2 / 9, abs=1e-6)


def _write_fixture(tmp_path):
    reviews = pa.table(
        {
            "comment_id": pa.array([1, 2, 3], pa.int64()),
            "title": pa.array(["t1", None, "t3"]),
            "body": pa.array(["b1", "b2", "b3"]),
            "advantages": pa.array([["a1"], None, None], pa.list_(pa.string())),
            "disadvantages": pa.array([None, ["d2", "d2b"], None], pa.list_(pa.string())),
        }
    )
    rows = pa.table(
        {
            "comment_id": pa.array([1, 2, 3], pa.int64()),
            "split": ["train", "train", "val"],
            "label": ["recommended", "no_idea", "recommended"],
            "keep": [True, False, True],
            "unique_in_split": [True, True, True],
        }
    )
    pq.write_table(reviews, tmp_path / "reviews.parquet")
    pq.write_table(rows, tmp_path / "rows.parquet")
    return tmp_path / "rows.parquet", tmp_path / "reviews.parquet"


def test_load_split_builds_text_and_applies_keep(tmp_path):
    con = duckdb.connect()
    rows, reviews = _write_fixture(tmp_path)

    kept = load_split(con, rows, reviews, "train", keep_only=True)
    assert kept["text"].tolist() == ["t1 . b1 . a1"]

    everything = load_split(con, rows, reviews, "train", keep_only=False)
    assert sorted(everything["text"]) == ["b2 . d2 . d2b", "t1 . b1 . a1"]


def test_load_split_limit_is_deterministic(tmp_path):
    con = duckdb.connect()
    count = 30
    pq.write_table(
        pa.table(
            {
                "comment_id": pa.array(range(count), pa.int64()),
                "title": ["t"] * count,
                "body": [f"b{i}" for i in range(count)],
                "advantages": pa.array([None] * count, pa.list_(pa.string())),
                "disadvantages": pa.array([None] * count, pa.list_(pa.string())),
            }
        ),
        tmp_path / "reviews.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "comment_id": pa.array(range(count), pa.int64()),
                "split": ["train"] * count,
                "label": ["recommended"] * count,
                "keep": [True] * count,
                "unique_in_split": [True] * count,
            }
        ),
        tmp_path / "rows.parquet",
    )
    args = (con, tmp_path / "rows.parquet", tmp_path / "reviews.parquet", "train")
    first = load_split(*args, limit=5, seed=3)
    second = load_split(*args, limit=5, seed=3)
    assert len(first) == 5
    assert first["text"].tolist() == second["text"].tolist()


def test_fit_and_predict_on_separable_text():
    texts = (["عالی بود", "خیلی عالی"] * 10) + (["افتضاح بود", "خیلی افتضاح"] * 10)
    texts += ["معمولی بود", "خیلی معمولی"] * 10
    labels = ["recommended"] * 20 + ["not_recommended"] * 20 + ["no_idea"] * 20
    vectorizer = fit_vectorizer(texts, min_df=1, max_features=1000)
    X = vectorizer.transform(texts)
    model = fit_model(X, labels, class_weight="balanced", c_value=4.0, max_iter=200)
    assert evaluate(labels, model.predict(X))["macro_f1"] == 1.0
