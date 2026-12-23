"""Streamlit entry point for the News Briefing application."""

import uuid

import pandas as pd
import streamlit as st
from langgraph.types import Command

from news_briefing.graph_builder import build_news_graph
from news_briefing.nodes import DATABASE_PATH
from news_briefing.storage import read_articles
from ui.components import article_card, brand_header
from ui.styles import apply_styles


st.set_page_config(page_title="The Daily Graph", page_icon="📰", layout="wide")
apply_styles()


def initial_state() -> dict:
    return {"source_index": 0, "stage": "next", "articles": [], "issues": [], "history": []}


def interrupt_payload(state: dict):
    interrupts = state.get("__interrupt__", [])
    return interrupts[0].value if interrupts else None


brand_header()

with st.sidebar:
    st.header("Control room")
    st.caption("Collect feeds and store unique articles.")
    if st.button("Refresh all sources", type="primary", use_container_width=True):
        graph = build_news_graph()
        config = {"configurable": {"thread_id": f"streamlit-{uuid.uuid4()}"}}
        state = graph.invoke(initial_state(), config)
        st.session_state.graph = graph
        st.session_state.config = config
        st.session_state.state = state
        st.rerun()

    if "graph" in st.session_state:
        state = st.session_state.state
        payload = interrupt_payload(state)
        if payload:
            st.markdown('<div class="issue-panel"><strong>Human decision required</strong>', unsafe_allow_html=True)
            st.write(f"**Source:** {payload.get('source')}")
            st.write(payload.get("issues"))
            st.markdown("</div>", unsafe_allow_html=True)
            decision = st.radio("Choose recovery", ["retry", "skip", "stop"], horizontal=True)
            if st.button("Resume graph", use_container_width=True):
                state = st.session_state.graph.invoke(Command(resume=decision), st.session_state.config)
                st.session_state.state = state
                st.rerun()
        history = state.get("history", [])
        if history:
            st.subheader("Recent activity")
            for item in reversed(history[-7:]):
                st.caption(f"• {item}")

rows = read_articles(DATABASE_PATH)
dataframe = pd.DataFrame(rows, columns=["id", "source", "title", "link", "published", "summary", "fetched_at"])
if dataframe.empty:
    st.info("No articles have been collected yet. Refresh all sources to begin.")
    st.stop()

for column in ("published", "summary", "title"):
    dataframe[column] = dataframe[column].fillna("")

search = st.text_input("Search headlines or summaries", placeholder="Try: election, economy, climate")
if search:
    needle = search.casefold()
    dataframe = dataframe[
        dataframe["title"].str.casefold().str.contains(needle)
        | dataframe["summary"].str.casefold().str.contains(needle)
    ]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Stories", len(dataframe))
m2.metric("Publishers", dataframe["source"].nunique())
m3.metric("Latest update", dataframe["fetched_at"].max()[:16] if len(dataframe) else "—")
m4.metric("Saved locally", len(read_articles(DATABASE_PATH)))

tab_names = ["Top Stories", *sorted(dataframe["source"].dropna().unique())]
tabs = st.tabs(tab_names)
for tab, source in zip(tabs, tab_names):
    with tab:
        st.markdown(f'<h2 class="section-heading">{"Today’s briefing" if source == "Top Stories" else source}</h2>', unsafe_allow_html=True)
        section = dataframe if source == "Top Stories" else dataframe[dataframe["source"] == source]
        section = section.sort_values(["fetched_at", "id"], ascending=[False, False]).reset_index(drop=True)
        if section.empty:
            st.info("No stories match the current search.")
            continue
        columns = st.columns(2)
        for position, (_, row) in enumerate(section.iterrows()):
            with columns[position % 2]:
                article_card(row)
