"""Streamlit UI: ask a question, see the answer with clickable citations.

Run with:
    streamlit run ui/app.py
"""

from __future__ import annotations

import os
from typing import Any

import requests
import streamlit as st

API_URL = os.environ.get("NPL_RAG_UI_API_URL", "http://localhost:8000")
API_KEY = os.environ.get("NPL_RAG_API_KEY", "")

st.set_page_config(page_title="Nepal Law RAG", page_icon="⚖️", layout="wide")

st.title("⚖️ Nepal Law RAG")
st.caption(
    "Ask about Nepal's Constitution and Acts in Nepali or English. "
    "Answers cite the law, section and page."
)


def _headers() -> dict[str, str]:
    return {"X-API-Key": API_KEY} if API_KEY else {}


@st.cache_data(ttl=30)
def health_check() -> dict[str, Any]:
    try:
        resp = requests.get(f"{API_URL}/health", timeout=5)
        return resp.json()
    except Exception as exc:
        return {"status": "unreachable", "detail": str(exc)}


status = health_check()
if status.get("status") != "ok":
    st.warning(
        f"API status: {status.get('status', 'unknown')} "
        f"(Qdrant reachable: {status.get('qdrant_reachable', '?')}). "
        "Start services with `make up`."
    )
else:
    st.success(
        f"API ready · experiment: {status.get('experiment', '?')} · v{status.get('version', '?')}"
    )

question = st.text_area(
    "Your question",
    placeholder="कामदारलाई वार्षिक बिदा कति दिन मिल्छ? / How many days of annual leave am I entitled to?",
    height=120,
)
col1, col2, col3 = st.columns([2, 1, 1])
language = col1.selectbox("Language", ["auto", "ne", "en"], index=0)
top_k = col2.number_input("top_k", min_value=1, max_value=30, value=5)
ask_clicked = col3.button("Ask", type="primary", use_container_width=True)

if ask_clicked:
    if not question.strip():
        st.error("Please enter a question.")
    else:
        with st.spinner("Retrieving and generating…"):
            try:
                resp = requests.post(
                    f"{API_URL}/ask",
                    json={"question": question.strip(), "language": language, "top_k": int(top_k)},
                    headers=_headers(),
                    timeout=90,
                )
            except Exception as exc:
                st.error(f"Request failed: {exc}")
                resp = None

        if resp is not None and resp.status_code == 200:
            data = resp.json()
            st.session_state["last"] = data
        elif resp is not None:
            st.error(f"Error {resp.status_code}: {resp.text}")

if "last" in st.session_state:
    data = st.session_state["last"]

    st.subheader("Answer")
    st.write(data["answer"])
    if data.get("refused"):
        st.info("The system declined to answer: the retrieved context was insufficient.")

    st.subheader("Citations")
    if not data.get("citations"):
        st.caption("No citations were attached to this answer.")
    for _i, cite in enumerate(data["citations"], start=1):
        law = cite["law_name"]
        section = f" §{cite['section_number']}" if cite.get("section_number") else ""
        page = f", p.{cite['page']}" if cite.get("page") else ""
        link = cite.get("source_url") or ""
        title = f"{law}{section}{page}"
        with st.container(border=True):
            if link:
                st.markdown(f"**[{title}]({link})**")
            else:
                st.markdown(f"**{title}**")
            st.caption(cite.get("snippet", ""))

    with st.expander("Details"):
        st.json(
            {
                "language": data.get("language"),
                "latency_ms": data.get("latency_ms"),
                "usage": data.get("usage"),
                "experiment": data.get("experiment"),
                "prompt_version": data.get("prompt_version"),
                "trace_id": data.get("trace_id"),
                "retrieved_chunk_ids": data.get("retrieved_chunk_ids"),
            }
        )

    st.subheader("Feedback")
    f1, f2 = st.columns(2)
    if f1.button("👍 Helpful"):
        trace_id = data.get("trace_id")
        if not trace_id:
            st.info("No trace id (Langfuse disabled).")
        else:
            fb = requests.post(
                f"{API_URL}/feedback",
                json={"trace_id": trace_id, "score": 1},
                headers=_headers(),
                timeout=15,
            )
            st.success("Thanks!") if fb.status_code == 200 else st.error(fb.text)
    if f2.button("👎 Not helpful"):
        trace_id = data.get("trace_id")
        if not trace_id:
            st.info("No trace id (Langfuse disabled).")
        else:
            fb = requests.post(
                f"{API_URL}/feedback",
                json={"trace_id": trace_id, "score": 0},
                headers=_headers(),
                timeout=15,
            )
            st.success(
                "Thanks — we'll use this to improve."
            ) if fb.status_code == 200 else st.error(fb.text)
