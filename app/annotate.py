"""Streamlit tool for verifying candidate golden items.

Run with: uv run streamlit run app/annotate.py
Every decision is saved immediately, so a session can be stopped and resumed.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

from digikala_assistant.evaluation.annotation import (
    load_pending,
    load_rejected,
    save_rejected,
    verify_item,
)
from digikala_assistant.evaluation.schema import Task, load_items, save_items

CANDIDATES = {
    Task.SEARCH: Path("evals/golden/candidates/search.jsonl"),
    Task.ANALYTICS: Path("evals/golden/candidates/analytics.jsonl"),
}
VERIFIED_DIR = Path("evals/golden/verified")
PRODUCTS = Path("data/processed/products.parquet")
REVIEWS = Path("data/processed/reviews.parquet")
RTL_CSS = "<style>textarea {direction: rtl; text-align: right;}</style>"


@st.cache_data(show_spinner=False)
def product_details(ids: tuple[int, ...]) -> pd.DataFrame:
    if not ids:
        return pd.DataFrame()
    id_list = ", ".join(str(int(pid)) for pid in ids)
    return (
        duckdb.connect()
        .execute(
            f"""
            SELECT p.product_id, p.title, p.brand, p.price_rial, p.rating_pct,
                   coalesce(r.n_labeled, 0) AS labeled_reviews,
                   round(r.rec_rate, 3) AS recommend_rate
            FROM read_parquet('{PRODUCTS}') p
            LEFT JOIN (
                SELECT product_id,
                       count(*) FILTER (WHERE recommendation IS NOT NULL) AS n_labeled,
                       count(*) FILTER (WHERE recommendation = 'recommended')::DOUBLE
                           / nullif(count(*) FILTER (WHERE recommendation IS NOT NULL), 0)
                           AS rec_rate
                FROM read_parquet('{REVIEWS}')
                WHERE product_id IN ({id_list})
                GROUP BY 1
            ) r USING (product_id)
            WHERE p.product_id IN ({id_list})
            ORDER BY p.product_id
            """
        )
        .df()
    )


st.set_page_config(page_title="Golden set annotation", layout="wide")
st.markdown(RTL_CSS, unsafe_allow_html=True)

task = Task(st.sidebar.selectbox("Task", [candidate.value for candidate in CANDIDATES]))
annotator = st.sidebar.text_input("Annotator name", value="mbsoroush").strip()

verified_path = VERIFIED_DIR / f"{task.value}.jsonl"
rejected_path = VERIFIED_DIR / f"{task.value}_rejected.json"
candidates = load_items(CANDIDATES[task])
verified = load_items(verified_path) if verified_path.exists() else []
rejected = load_rejected(rejected_path)
pending = load_pending(candidates, verified, rejected)

st.sidebar.write(
    f"Verified: {len(verified)}  \nRejected: {len(rejected)}  \nPending: {len(pending)}"
)

if not pending:
    st.success("Nothing left to verify for this task.")
    st.stop()

item = pending[0]
st.caption(item.id)
query = st.text_area(
    "Query (rewrite it in natural Persian)", value=item.query, key=f"query-{item.id}"
)
st.write("Structured intent")
st.json(item.structured_intent)

keep_ids = None
if item.task is Task.SEARCH:
    details = product_details(tuple(item.relevant_products))
    details.insert(0, "keep", True)
    edited = st.data_editor(
        details,
        key=f"gold-{item.id}",
        hide_index=True,
        disabled=[column for column in details.columns if column != "keep"],
    )
    keep_ids = [int(pid) for pid in edited.loc[edited["keep"], "product_id"]]
else:
    st.write("Reference answer (computed from the data)")
    st.json(item.reference_answer)

accept_col, reject_col = st.columns(2)
if accept_col.button("Accept", type="primary"):
    try:
        done = verify_item(item, annotator=annotator, query=query, relevant_products=keep_ids)
    except ValueError as error:
        st.error(str(error))
    else:
        save_items([*verified, done], verified_path)
        st.rerun()
if reject_col.button("Reject"):
    save_rejected([*rejected, item.id], rejected_path)
    st.rerun()
