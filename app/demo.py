"""Streamlit demo over the assistant graph. Needs a local Ollama server (`ollama serve`)."""

from __future__ import annotations

import html
import os
import time
from dataclasses import asdict

import streamlit as st

from digikala_assistant.graph.assemble import build_assistant
from digikala_assistant.ui import (
    describe,
    detail_comment_ids,
    evidence,
    usage_delta,
    usage_total,
)

MAX_SELECTED = 2
MAX_MATCHES = 12

st.set_page_config(page_title="Digikala shopping assistant", layout="wide")


@st.cache_resource(show_spinner="Loading indexes and models, this takes a moment...")
def load_assistant():
    return build_assistant(model=os.environ.get("ASSISTANT_MODEL") or "gemma4:12b")


def rtl(text: str) -> str:
    body = html.escape(text).replace("\n", "<br>")
    return f'<div dir="rtl" style="text-align: right">{body}</div>'


def select(product_id: int) -> None:
    chosen = st.session_state.selected
    if product_id not in chosen and len(chosen) < MAX_SELECTED:
        chosen.append(product_id)


def deselect(product_id: int) -> None:
    st.session_state.selected.remove(product_id)


def clear() -> None:
    st.session_state.selected.clear()


def render_turn(turn: dict) -> None:
    with st.chat_message("user"):
        st.markdown(rtl(turn["query"]), unsafe_allow_html=True)
    with st.chat_message("assistant"):
        st.markdown(rtl(turn["reply"]), unsafe_allow_html=True)
        usage = turn["usage"]
        st.caption(
            f"route: {turn['intent']} | products selected: {len(turn['selected'])} | "
            f"{turn['seconds']:.1f} s | {usage['requests']} model calls | "
            f"{usage['input_tokens']} in, {usage['output_tokens']} out tokens"
        )
        if turn["evidence"] or turn["notes"]:
            with st.expander("Evidence"):
                for line in turn["notes"]:
                    st.text(line)
                for item in turn["evidence"]:
                    prefix = f"{item['label']}: " if item["label"] else ""
                    st.markdown(rtl(prefix + item["claim"]), unsafe_allow_html=True)
                    for comment_id, text in item["reviews"]:
                        st.markdown(rtl(f"[{comment_id}] {text}"), unsafe_allow_html=True)


assistant = load_assistant()
st.session_state.setdefault("history", [])
st.session_state.setdefault("selected", [])

with st.sidebar:
    st.header("Selected products")
    st.caption("Review questions need one product, comparisons two.")
    for product_id in st.session_state.selected:
        st.button(
            f"remove {product_id}: {assistant.titles.get(product_id, '?')[:40]}",
            key=f"drop{product_id}",
            on_click=deselect,
            args=(product_id,),
        )
    st.button("Clear selection", on_click=clear)
    term = st.text_input("Find a product by words in its title")
    if term:
        matches = [(pid, title) for pid, title in assistant.titles.items() if term in title]
        for product_id, title in matches[:MAX_MATCHES]:
            st.button(
                f"{product_id}: {title[:45]}",
                key=f"add{product_id}",
                on_click=select,
                args=(product_id,),
                disabled=len(st.session_state.selected) >= MAX_SELECTED,
            )
        st.caption(f"{len(matches)} matches, showing {min(len(matches), MAX_MATCHES)}")

st.title("Digikala shopping assistant")
st.caption("Runs on a local model through Ollama. Unofficial project on public Digikala data.")
for turn in st.session_state.history:
    render_turn(turn)

prompt = st.chat_input("Ask about a product, compare two, search, or ask for category statistics")
if prompt:
    selected = list(st.session_state.selected)
    before = usage_total(assistant.ledger.summary())
    start = time.perf_counter()
    try:
        state = assistant.ask(prompt, selected)
    except Exception as error:
        st.error(f"The model call failed ({type(error).__name__}). Is `ollama serve` running?")
        st.stop()
    seconds = time.perf_counter() - start
    usage = usage_delta(before, usage_total(assistant.ledger.summary()))
    detail = state.get("detail")
    texts = assistant.review_texts(detail_comment_ids(detail))
    st.session_state.history.append(
        {
            "query": prompt,
            "reply": state["reply"],
            "intent": state["intent"],
            "selected": selected,
            "seconds": seconds,
            "usage": usage,
            "evidence": [asdict(item) for item in evidence(detail, texts)],
            "notes": describe(detail),
        }
    )
    st.rerun()
