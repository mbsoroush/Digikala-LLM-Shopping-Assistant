"""Baseline recommendation classifier: TF-IDF + logistic regression on review text.

Text only (title, body, pros, cons). No rating feature, so the score reflects what the
text alone carries. Metrics are reported on validation, on the full test split, and on
the test rows whose text is unique within the split (the figure to trust).
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import joblib
import mlflow
import numpy as np
import pandas as pd
import typer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from digikala_assistant.data.sampling import LABELS

app = typer.Typer(add_completion=False)

TEXT_SQL = (
    "concat_ws(' . ', r.title, r.body, "
    "array_to_string(r.advantages, ' . '), array_to_string(r.disadvantages, ' . '))"
)


def load_split(
    con: duckdb.DuckDBPyConnection,
    rows: Path,
    reviews: Path,
    split: str,
    *,
    keep_only: bool = True,
    limit: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    keep = "AND c.keep" if keep_only else ""
    order = (
        f"ORDER BY hash(c.comment_id + {int(seed)}) LIMIT {int(limit)}"
        if limit
        else "ORDER BY c.comment_id"
    )
    frame = con.execute(
        f"""
        SELECT {TEXT_SQL} AS text, c.label, c.unique_in_split
        FROM read_parquet('{rows}') c
        JOIN read_parquet('{reviews}') r ON c.comment_id = r.comment_id
        WHERE c.split = '{split}' {keep}
        {order}
        """
    ).df()
    frame["text"] = frame["text"].fillna("")
    return frame


def evaluate(y_true, y_pred) -> dict:
    labels = list(LABELS)
    per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        **{f"f1_{label}": float(value) for label, value in zip(labels, per_class, strict=True)},
        "n": int(len(y_true)),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def majority_label(train_labels: pd.Series) -> str:
    return str(train_labels.value_counts().idxmax())


def fit_vectorizer(texts, *, min_df: int, max_features: int) -> TfidfVectorizer:
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=True,
        dtype=np.float32,
    )
    vectorizer.fit(texts)
    return vectorizer


def fit_model(X, y, *, class_weight: str | None, c_value: float, max_iter: int):
    model = LogisticRegression(C=c_value, class_weight=class_weight, max_iter=max_iter)
    model.fit(X, y)
    return model


def _scalars(metrics: dict) -> dict[str, float]:
    return {key: value for key, value in metrics.items() if key != "confusion"}


@app.command()
def main(
    rows: Path = Path("data/splits/classifier_rows.parquet"),
    reviews: Path = Path("data/processed/reviews.parquet"),
    max_train: int = 500_000,
    min_df: int = 5,
    max_features: int = 500_000,
    c_value: float = 4.0,
    max_iter: int = 200,
    seed: int = 42,
    tracking_uri: str = "sqlite:///mlflow.db",
    experiment: str = "recommendation-baseline",
    model_path: Path = Path("artifacts/baseline/model.joblib"),
) -> None:
    con = duckdb.connect()
    train = load_split(con, rows, reviews, "train", limit=max_train or None, seed=seed)
    val = load_split(con, rows, reviews, "val", keep_only=False)
    test = load_split(con, rows, reviews, "test", keep_only=False)
    typer.echo(f"train={len(train):,} val={len(val):,} test={len(test):,}")

    vectorizer = fit_vectorizer(train["text"], min_df=min_df, max_features=max_features)
    typer.echo(f"vocabulary: {len(vectorizer.vocabulary_):,} features")
    X_train = vectorizer.transform(train["text"])
    X_val = vectorizer.transform(val["text"])
    X_test = vectorizer.transform(test["text"])
    unique = test["unique_in_split"].to_numpy(dtype=bool)
    eval_sets = {
        "val": (X_val, val["label"]),
        "test": (X_test, test["label"]),
        "test_unique": (X_test[unique], test.loc[unique, "label"]),
    }

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    common = {
        "max_train": max_train,
        "min_df": min_df,
        "max_features": max_features,
        "seed": seed,
        "features": "title+body+pros+cons, text only",
    }

    majority = majority_label(train["label"])
    with mlflow.start_run(run_name="majority"):
        mlflow.log_params({**common, "model": "majority", "label": majority})
        for name, (_, y) in eval_sets.items():
            metrics = evaluate(y, [majority] * len(y))
            mlflow.log_metrics({f"{name}_{k}": v for k, v in _scalars(metrics).items()})
            typer.echo(f"majority {name}: macro_f1={metrics['macro_f1']:.4f}")

    best_val, best = -1.0, None
    for run_name, class_weight in (("tfidf_lr_plain", None), ("tfidf_lr_balanced", "balanced")):
        model = fit_model(
            X_train, train["label"], class_weight=class_weight, c_value=c_value, max_iter=max_iter
        )
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(
                {
                    **common,
                    "model": "tfidf+logreg",
                    "class_weight": str(class_weight),
                    "C": c_value,
                    "max_iter": max_iter,
                    "n_features": len(vectorizer.vocabulary_),
                }
            )
            confusions = {}
            for name, (X, y) in eval_sets.items():
                metrics = evaluate(y, model.predict(X))
                mlflow.log_metrics({f"{name}_{k}": v for k, v in _scalars(metrics).items()})
                confusions[name] = metrics["confusion"]
                typer.echo(
                    f"{run_name} {name}: macro_f1={metrics['macro_f1']:.4f} "
                    f"acc={metrics['accuracy']:.4f} "
                    f"f1(rec/not/no)={metrics['f1_recommended']:.3f}/"
                    f"{metrics['f1_not_recommended']:.3f}/{metrics['f1_no_idea']:.3f}"
                )
                if name == "val" and metrics["macro_f1"] > best_val:
                    best_val, best = metrics["macro_f1"], (run_name, model)
            mlflow.log_dict({"labels": list(LABELS), "confusion": confusions}, "confusion.json")

    if best is not None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"vectorizer": vectorizer, "model": best[1], "labels": list(LABELS)}, model_path
        )
        typer.echo(f"saved {best[0]} (val macro_f1={best_val:.4f}) to {model_path}")


if __name__ == "__main__":
    app()
