"""A small LangGraph example that uses requests instead of an LLM.

Run this file with: python learn_langgraph/graph.py

The graph starts with an intentionally bad URL. The "resolve issues" node fixes
it, then "next" and "previous" nodes move through a small URL list.
"""

from html.parser import HTMLParser
from typing import Literal, TypedDict

import requests
from langgraph.graph import END, START, StateGraph


URLS = [
    "https://example.com",
    "https://example.org",
]


class ScraperState(TypedDict, total=False):
    url: str
    index: int
    html: str
    status_code: int | None
    error: str
    title: str
    headings: list[str]
    issues: list[str]
    stage: Literal["resolve", "next", "previous", "finish"]
    history: list[str]
    visit_count: int


class TextExtractor(HTMLParser):
    """Collect text from title and h1 elements."""

    def __init__(self) -> None:
        super().__init__()
        self.current_tag: str | None = None
        self.title_parts: list[str] = []
        self.heading_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"title", "h1"}:
            self.current_tag = tag

    def handle_endtag(self, tag: str) -> None:
        if tag == self.current_tag:
            self.current_tag = None

    def handle_data(self, data: str) -> None:
        text = " ".join(data.split())
        if not text:
            return
        if self.current_tag == "title":
            self.title_parts.append(text)
        elif self.current_tag == "h1":
            self.heading_parts.append(text)


def fetch_page(state: ScraperState) -> ScraperState:
    url = state["url"]
    try:
        response = requests.get(url, timeout=10)
        return {
            "html": response.text,
            "status_code": response.status_code,
            "error": "",
            "history": [*state.get("history", []), f"fetch {url}"],
            "visit_count": state.get("visit_count", 0) + 1,
        }
    except requests.RequestException as exc:
        return {
            "html": "",
            "status_code": None,
            "error": str(exc),
            "history": [*state.get("history", []), f"fetch {url} failed"],
            "visit_count": state.get("visit_count", 0) + 1,
        }


def analyze_page(state: ScraperState) -> ScraperState:
    parser = TextExtractor()
    parser.feed(state.get("html", ""))

    title = " ".join(parser.title_parts).strip()
    headings = parser.heading_parts
    issues: list[str] = []

    if state.get("error"):
        issues.append("request failed")
    if state.get("status_code") != 200:
        issues.append(f"unexpected status: {state.get('status_code')}")
    if not title:
        issues.append("missing title")

    return {"title": title, "headings": headings, "issues": issues}


def resolve_issues(state: ScraperState) -> ScraperState:
    index = state.get("index", 0)
    fallback_url = URLS[index]
    return {
        "url": fallback_url,
        "issues": [],
        "stage": "next",
        "history": [*state.get("history", []), f"resolved URL to {fallback_url}"],
    }


def next_page(state: ScraperState) -> ScraperState:
    next_index = min(state["index"] + 1, len(URLS) - 1)
    return {
        "index": next_index,
        "url": URLS[next_index],
        "stage": "previous",
        "history": [*state.get("history", []), f"next -> {URLS[next_index]}"],
    }


def previous_page(state: ScraperState) -> ScraperState:
    previous_index = max(state["index"] - 1, 0)
    return {
        "index": previous_index,
        "url": URLS[previous_index],
        "stage": "finish",
        "history": [*state.get("history", []), f"previous -> {URLS[previous_index]}"],
    }


def finish(state: ScraperState) -> ScraperState:
    print(f"Finished: {state['title']}")
    print(f"Headings: {state.get('headings', [])}")
    print(f"Visits: {state.get('visit_count', 0)}")
    print("History:")
    for item in state.get("history", []):
        print(f"  - {item}")
    return {}


def route_after_analysis(state: ScraperState) -> Literal["resolve_issues", "next_page", "previous_page", "finish"]:
    if state.get("issues"):
        return "resolve_issues"

    stage = state.get("stage")
    if stage == "next":
        return "next_page"
    if stage == "previous":
        return "previous_page"
    return "finish"


builder = StateGraph(ScraperState)
builder.add_node("fetch", fetch_page)
builder.add_node("analyze", analyze_page)
builder.add_node("resolve_issues", resolve_issues)
builder.add_node("next_page", next_page)
builder.add_node("previous_page", previous_page)
builder.add_node("finish", finish)

builder.add_edge(START, "fetch")
builder.add_edge("fetch", "analyze")
builder.add_conditional_edges("analyze", route_after_analysis)
builder.add_edge("resolve_issues", "fetch")
builder.add_edge("next_page", "fetch")
builder.add_edge("previous_page", "fetch")
builder.add_edge("finish", END)

graph = builder.compile()


if __name__ == "__main__":
    graph.invoke(
        {
            "url": "https://not-a-real-domain-for-this-example.invalid",
            "index": 0,
            "stage": "resolve",
            "history": [],
            "visit_count": 0,
        }
    )