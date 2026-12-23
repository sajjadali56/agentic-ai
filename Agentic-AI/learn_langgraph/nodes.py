from pathlib import Path

import requests
from langgraph.types import interrupt

from learn_langgraph.rss_parser import parse_feed
from learn_langgraph.sources import NEWS_SOURCES, get_source
from learn_langgraph.state import NewsState
from learn_langgraph.storage import export_csv, init_database, save_articles


DATABASE_PATH = Path(__file__).resolve().parent / "news.db"
CSV_PATH = Path(__file__).resolve().parent / "news.csv"


def fetch_feed(state: NewsState) -> NewsState:
    source = get_source(state["source_index"])
    try:
        response = requests.get(
            source["url"],
            timeout=20,
            headers={"User-Agent": "LangGraphNewsLearningExample/1.0"},
        )
        response.raise_for_status()
        return {
            "feed_xml": response.text,
            "issues": [],
            "history": [*state.get("history", []), f"fetched {source['name']}"],
        }
    except requests.RequestException as exc:
        return {
            "feed_xml": "",
            "issues": [f"{source['name']} fetch failed: {exc}"],
            "history": [*state.get("history", []), f"{source['name']} fetch failed"],
        }


def parse_feed_node(state: NewsState) -> NewsState:
    source = get_source(state["source_index"])
    try:
        articles = parse_feed(state.get("feed_xml", ""), source["name"])
        issues = [] if articles else ["feed contained no parseable articles"]
        return {
            "articles": articles,
            "issues": issues,
            "history": [
                *state.get("history", []),
                f"parsed {len(articles)} articles from {source['name']}",
            ],
        }
    except Exception as exc:
        return {
            "articles": [],
            "issues": [f"{source['name']} parse failed: {exc}"],
            "history": [*state.get("history", []), f"{source['name']} parse failed"],
        }


def resolve_issues(state: NewsState) -> NewsState:
    source = get_source(state["source_index"])
    decision = interrupt(
        {
            "type": "source_issue",
            "source": source["name"],
            "issues": state.get("issues", []),
            "question": "Choose retry, skip, or stop.",
        }
    )

    if decision == "retry":
        return {
            "source_index": state["source_index"],
            "stage": "next",
            "issues": [],
            "history": [*state.get("history", []), f"human chose retry for {source['name']}"],
        }

    if decision == "skip":
        index = state["source_index"] + 1
        stage = "next" if index < len(NEWS_SOURCES) else "finish"
        return {
            "source_index": index,
            "stage": stage,
            "issues": [],
            "history": [*state.get("history", []), f"human chose skip for {source['name']}"],
        }

    if decision == "stop":
        return {
            "stage": "finish",
            "issues": [],
            "history": [*state.get("history", []), f"human chose stop at {source['name']}"],
        }

    return {
        "stage": "finish",
        "issues": [],
        "history": [*state.get("history", []), "unknown human choice; stopped safely"],
    }


def next_source(state: NewsState) -> NewsState:
    index = state["source_index"] + 1
    if index >= len(NEWS_SOURCES):
        return {"stage": "finish", "history": [*state.get("history", []), "finished sources"]}

    source = get_source(index)
    return {
        "source_index": index,
        "stage": "next",
        "history": [*state.get("history", []), f"next -> {source['name']}"],
    }


def previous_source(state: NewsState) -> NewsState:
    index = max(state["source_index"] - 1, 0)
    source = get_source(index)
    if index == 0 and state["source_index"] == 0:
        return {
            "source_index": index,
            "stage": "finish",
            "history": [*state.get("history", []), "already at first source"],
        }

    return {
        "source_index": index,
        "stage": "finish" if index == 0 else "previous",
        "history": [*state.get("history", []), f"previous -> {source['name']}"],
    }


def save_results(state: NewsState) -> NewsState:
    init_database(DATABASE_PATH)
    inserted = save_articles(DATABASE_PATH, state.get("articles", []))
    exported = export_csv(DATABASE_PATH, CSV_PATH)
    print(f"Saved {inserted} new article(s) to {DATABASE_PATH}")
    print(f"Exported {exported} article(s) to {CSV_PATH}")
    return {"history": [*state.get("history", []), "saved articles"]}


def finish(state: NewsState) -> NewsState:
    init_database(DATABASE_PATH)
    articles = state.get("articles", [])
    if articles:
        inserted = save_articles(DATABASE_PATH, articles)
        print(f"Final source: saved {inserted} new article(s)")
    exported = export_csv(DATABASE_PATH, CSV_PATH)
    print(f"CSV export: {CSV_PATH} ({exported} rows)")
    print("History:")
    for item in state.get("history", []):
        print(f"  - {item}")
    return {}
