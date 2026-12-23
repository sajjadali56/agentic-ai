"""Streamlit dashboard for the LangGraph news example.

Run from the project directory:
    python -m streamlit run learn_langgraph/app.py
"""

import uuid

import pandas as pd
import streamlit as st
from langgraph.types import Command

from learn_langgraph.graph_builder import build_news_graph
from learn_langgraph.nodes import DATABASE_PATH
from learn_langgraph.storage import read_articles


st.set_page_config(
    page_title="News Feed Explorer",
    page_icon="N",
    layout="wide",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 2rem; }
      [data-testid="stMetric"] {
          background: #f8fafc;
          border: 1px solid #e2e8f0;
          border-radius: 14px;
          padding: 16px;
      }
      .issue-box {
          background: #fff7ed;
          border: 1px solid #fed7aa;
          border-radius: 12px;
          padding: 14px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def initial_state() -> dict:
    return {
        "source_index": 0,
        "stage": "next",
        "articles": [],
        "issues": [],
        "history": [],
    }


def get_interrupt(state: dict):
    interrupts = state.get("__interrupt__", [])
    return interrupts[0].value if interrupts else None


st.title("News Feed Explorer")
st.caption("LangGraph + RSS feeds + SQLite")

left, right = st.columns([1, 3])

with left:
    st.subheader("Run")
    st.write("Fetch BBC News, The Guardian, and NPR.")
    if st.button("Run graph", type="primary", use_container_width=True):
        graph = build_news_graph()
        thread_id = f"streamlit-{uuid.uuid4()}"
        config = {"configurable": {"thread_id": thread_id}}
        state = graph.invoke(initial_state(), config)
        st.session_state.graph = graph
        st.session_state.config = config
        st.session_state.state = state
        st.rerun()

    if "graph" in st.session_state:
        state = st.session_state.state
        payload = get_interrupt(state)
        if payload:
            st.markdown('<div class="issue-box">', unsafe_allow_html=True)
            st.markdown("**Human decision required**")
            st.write(f"Source: **{payload.get('source')}**")
            st.write(payload.get("issues"))
            st.markdown("</div>", unsafe_allow_html=True)

            decision = st.radio(
                "What should happen?",
                ["retry", "skip", "stop"],
                horizontal=False,
            )
            if st.button("Resume graph", use_container_width=True):
                resumed = st.session_state.graph.invoke(
                    Command(resume=decision),
                    st.session_state.config,
                )
                st.session_state.state = resumed
                st.rerun()

        history = state.get("history", [])
        if history:
            st.subheader("Run history")
            for item in reversed(history[-8:]):
                st.write(f"• {item}")

with right:
    rows = read_articles(DATABASE_PATH)
    dataframe = pd.DataFrame(rows)

    if dataframe.empty:
        st.info("Run the graph to collect articles.")
    else:
        source_filter = st.multiselect(
            "Filter sources",
            sorted(dataframe["source"].unique()),
            default=sorted(dataframe["source"].unique()),
        )
        filtered = dataframe[dataframe["source"].isin(source_filter)].copy()

        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Articles", len(filtered))
        metric2.metric("Sources", filtered["source"].nunique())
        metric3.metric("Stored in SQLite", len(dataframe))

        search = st.text_input("Search title or summary")
        if search:
            needle = search.casefold()
            filtered = filtered[
                filtered["title"].fillna("").str.casefold().str.contains(needle)
                | filtered["summary"].fillna("").str.casefold().str.contains(needle)
            ]

        st.subheader("Articles")
        st.dataframe(
            filtered[
                ["source", "title", "published", "summary", "link", "fetched_at"]
            ].sort_values(["source", "fetched_at"], ascending=[True, False]),
            column_config={
                "source": st.column_config.TextColumn("Source", width="small"),
                "title": st.column_config.TextColumn("Title", width="large"),
                "published": st.column_config.TextColumn("Published", width="medium"),
                "summary": st.column_config.TextColumn("Summary", width="large"),
                "link": st.column_config.LinkColumn("Article", display_text="Open"),
                "fetched_at": st.column_config.TextColumn("Fetched", width="medium"),
            },
            hide_index=True,
            use_container_width=True,
            height=560,
        )
