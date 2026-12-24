"""News Briefing page: run the LangGraph RSS workflow and browse the archive."""

import uuid

import pandas as pd
import streamlit as st
from langgraph.types import Command

from news_briefing.graph_builder import build_news_graph
from news_briefing.nodes import DATABASE_PATH
from news_briefing.sources import NEWS_SOURCES
from news_briefing.storage import read_articles
from ui.components import (
    article_grid,
    callout,
    control_panel,
    empty_state,
    graph_diagram,
    hero,
    section_title,
    status_strip,
    steps,
    timeline,
)

# Session-state keys are prefixed so other modules can't collide with them.
GRAPH, CONFIG, STATE = "news.graph", "news.config", "news.state"
COLUMNS = ["id", "source", "title", "link", "published", "summary", "fetched_at"]


def initial_state() -> dict:
    return {"source_index": 0, "stage": "next", "articles": [], "issues": [], "history": []}


def pending_interrupt(state: dict | None):
    interrupts = (state or {}).get("__interrupt__", [])
    return interrupts[0].value if interrupts else None


def run_graph(payload) -> None:
    """Invoke (or resume) the graph and keep the result in session state."""
    with st.spinner("Walking the feeds…"):
        st.session_state[STATE] = st.session_state[GRAPH].invoke(payload, st.session_state[CONFIG])
    st.rerun()


@st.cache_resource
def diagram_graph():
    return build_news_graph()


# ---------------------------------------------------------------- header and inputs

hero(
    eyebrow="Module · LangGraph workflow",
    title="The Daily Graph",
    subtitle="Independent RSS briefing, collected node by node and archived locally in SQLite.",
    chips=[source["name"] for source in NEWS_SOURCES],
    docked=True,
)

all_rows = read_articles(DATABASE_PATH)
everything = pd.DataFrame(all_rows, columns=COLUMNS).fillna("")
frame = everything

with control_panel("news"):
    left, right = st.columns([4, 1.4], vertical_alignment="center")
    search = left.text_input(
        "Search", placeholder="Search headlines and summaries, e.g. election, economy, climate",
        label_visibility="collapsed", icon=":material/search:",
    )
    refresh = right.button("Refresh all sources", type="primary", icon=":material/sync:", width="stretch")
    if refresh:
        st.session_state[GRAPH] = build_news_graph()
        st.session_state[CONFIG] = {"configurable": {"thread_id": f"streamlit-{uuid.uuid4()}"}}
        run_graph(initial_state())

    state = st.session_state.get(STATE)
    payload = pending_interrupt(state)
    if payload:
        callout(f"Paused at {payload.get('source')}", "; ".join(payload.get("issues", [])))
        choice, action = st.columns([4, 1.4], vertical_alignment="bottom")
        decision = choice.radio("How should the graph recover?", ["retry", "skip", "stop"], horizontal=True)
        if action.button("Resume graph", icon=":material/play_arrow:", width="stretch"):
            run_graph(Command(resume=decision))

    chosen = "All"
    if all_rows:
        publishers = ["All", *sorted(everything["source"].unique())]
        chosen = st.pills("Publisher", publishers, default="All", label_visibility="collapsed") or "All"
        if search:
            needle = search.casefold()
            frame = frame[
                frame["title"].str.casefold().str.contains(needle, regex=False)
                | frame["summary"].str.casefold().str.contains(needle, regex=False)
            ]
        if chosen != "All":
            frame = frame[frame["source"] == chosen]

    status_strip([
        (f"{len(frame)} of {len(all_rows)}", "stories shown"),
        (len(NEWS_SOURCES), "feeds"),
        (everything["fetched_at"].max()[:16] if all_rows else "never", "last fetch (UTC)"),
    ])

    history = (state or {}).get("history", [])
    if history:
        with st.expander(f"Last run: {len(history)} steps", icon=":material/history:"):
            timeline(history)

# ---------------------------------------------------------------- content

briefing_tab, how_tab = st.tabs([":material/feed: Briefing", ":material/account_tree: How it works"])

with briefing_tab:
    if not all_rows:
        empty_state("🗞️", "Nothing collected yet", "Press “Refresh all sources” above to run the graph.")
    else:
        frame = frame.sort_values(["fetched_at", "id"], ascending=[False, False])
        section_title("Today’s briefing" if chosen == "All" else chosen, f"{len(frame)} stories")
        if frame.empty:
            empty_state("🔎", "No matches", "Try a different search term or publisher.")
        else:
            # The day is enough on a card: "Wed, 23 Dec 2026 09:00:29 GMT" -> "Wed, 23 Dec 2026"
            days = frame["published"].str.replace(r"\s\d\d:.*$", "", regex=True)
            article_grid(frame.assign(published=days).to_dict("records"))

with how_tab:
    section_title("The graph", "Dashed orange edges are conditional routes")
    graph_diagram(diagram_graph())
    section_title("One run, step by step")
    steps(
        [
            ("fetch_feed", "Downloads the RSS XML for the current source_index with requests."),
            ("parse_feed", "Turns XML <item>s into Article dicts; empty or broken feeds produce issues."),
            ("route_after_parse", "Issues → resolve_issues, otherwise → save_results."),
            ("resolve_issues", "Calls interrupt(): the graph pauses and the UI asks you to retry, skip or stop."),
            ("save_results", "INSERT OR IGNORE into SQLite so duplicates are dropped, then exports CSV."),
            ("next_source → finish", "Advances source_index until every feed is processed, then ends."),
        ]
    )
