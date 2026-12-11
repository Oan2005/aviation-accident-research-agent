"""Streamlit front end for the Aviation Accident Research Agent.

It talks to the FastAPI service (POST /ask, GET /accidents/{ntsb_no}), so start that first:
    uvicorn app.main:app --port 8000
    streamlit run ui/streamlit_app.py
"""

from __future__ import annotations

import os
from typing import Any

import requests
import streamlit as st

API_URL = os.environ.get("AGENT_API_URL", "http://127.0.0.1:8000").rstrip("/")
ASK_TIMEOUT_S = 180

EXAMPLES = [
    "What were the common causes of runway excursions in regional jets since 2015?",
    "How many accidents in 2019 were fatal?",
    "Which phase of flight had the most fatal accidents in 2018?",
    "What typically happens in fuel exhaustion accidents?",
]

TOOL_LABELS = {
    "sql_query": ":blue-badge[SQL] structured query",
    "search_reports": ":violet-badge[RAG] narrative search",
}

st.set_page_config(page_title="Aviation Accident Research Agent", page_icon="✈️", layout="wide")


# ---------- API calls ----------

@st.cache_data(ttl=30, show_spinner=False)
def api_healthy() -> bool:
    try:
        return requests.get(f"{API_URL}/health", timeout=3).ok
    except requests.RequestException:
        return False


@st.cache_data(show_spinner=False)
def fetch_accident(ntsb_no: str) -> dict[str, Any] | None:
    try:
        resp = requests.get(f"{API_URL}/accidents/{ntsb_no}", timeout=10)
    except requests.RequestException:
        return None
    return resp.json() if resp.ok else None


def ask_agent(question: str) -> dict[str, Any]:
    try:
        resp = requests.post(f"{API_URL}/ask", json={"question": question}, timeout=ASK_TIMEOUT_S)
    except requests.RequestException as exc:
        return {"error": f"Could not reach the API at {API_URL}: {exc}"}
    if not resp.ok:
        detail = resp.json().get("detail", resp.text) if resp.headers.get("content-type", "").startswith("application/json") else resp.text
        return {"error": f"API error {resp.status_code}: {detail}"}
    return resp.json()


# ---------- rendering ----------

def render_steps(steps: list[dict[str, str]]) -> None:
    if not steps:
        return
    with st.expander(f"How the agent worked · {len(steps)} tool call{'s' if len(steps) != 1 else ''}"):
        for i, step in enumerate(steps, 1):
            st.markdown(f"**{i}.** {TOOL_LABELS.get(step['tool'], step['tool'])}")
            if step["tool"] == "sql_query":
                st.code(step["input"], language="sql")
            else:
                st.markdown(f"> {step['input']}")


def render_accident(ntsb_no: str) -> None:
    acc = fetch_accident(ntsb_no)
    with st.expander(f"✈️ {ntsb_no}" + (f" · {acc['event_date']}" if acc and acc.get("event_date") else "")):
        if acc is None:
            st.caption("Details not found in the local database.")
            return
        cols = st.columns(4)
        cols[0].metric("Phase", acc.get("phase_of_flight") or "–")
        cols[1].metric("Damage", acc.get("damage") or "–")
        cols[2].metric("Highest injury", acc.get("highest_injury") or "None")
        cols[3].metric("Purpose", acc.get("purpose_of_flight") or "–")
        if acc.get("finding"):
            st.markdown(f"**Primary finding:** {acc['finding']}")
        if acc.get("occurrences"):
            st.markdown(f"**Sequence:** {acc['occurrences'].replace('*', ' ★')}")
        if acc.get("narrative"):
            st.markdown("**Narrative**")
            st.caption(acc["narrative"])


def render_response(resp: dict[str, Any]) -> None:
    if "error" in resp:
        st.error(resp["error"])
        return
    st.markdown(resp["answer"])
    render_steps(resp.get("steps", []))
    cited = resp.get("cited_ntsb_numbers", [])
    if cited:
        st.markdown(f"**Cited accidents** ({len(cited)})")
        for ntsb_no in cited:
            render_accident(ntsb_no)


# ---------- sidebar ----------

with st.sidebar:
    st.header("✈️ NTSB Research Agent")
    if api_healthy():
        st.success("API online", icon="🟢")
    else:
        st.error(f"API offline at {API_URL}. Start it with `uvicorn app.main:app`.", icon="🔴")

    st.subheader("Try a question")
    for example in EXAMPLES:
        if st.button(example, width="stretch"):
            st.session_state.pending = example

    st.divider()
    st.caption(
        "A LangChain ReAct agent picks between **SQL** (counts, filters, grouping) and "
        "**RAG** narrative search, then cites NTSB numbers.\n\n"
        "Data: 9,693 NTSB accidents, 2008–2020 (FuzzyLabs/ntsb-accident-extraction). "
        "Mostly general aviation, with no make/model column."
    )
    if st.button("Clear conversation", width="stretch"):
        st.session_state.history = []


# ---------- main chat ----------

st.title("Aviation Accident Research Agent")
st.caption("Ask about NTSB accidents: counts and trends, or what happened and why.")

st.session_state.setdefault("history", [])

for turn in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant", avatar="✈️"):
        render_response(turn["response"])

question = st.chat_input("Ask about NTSB accidents…") or st.session_state.pop("pending", None)
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant", avatar="✈️"):
        with st.spinner("Querying the database and reports…"):
            response = ask_agent(question)
        render_response(response)
    st.session_state.history.append({"question": question, "response": response})
