from typing import Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from learn_langgraph.nodes import (
    fetch_feed,
    finish,
    next_source,
    parse_feed_node,
    previous_source,
    resolve_issues,
    save_results,
)
from learn_langgraph.state import NewsState


def route_after_parse(state: NewsState) -> Literal["resolve_issues", "save_results"]:
    return "resolve_issues" if state.get("issues") else "save_results"


def route_after_save(state: NewsState) -> Literal["next_source", "previous_source", "finish"]:
    stage = state.get("stage")
    if stage == "previous":
        return "previous_source"
    if stage == "next":
        return "next_source"
    return "finish"


def route_after_navigation(state: NewsState) -> Literal["fetch_feed", "finish"]:
    return "finish" if state.get("stage") == "finish" else "fetch_feed"


def route_after_resolve(state: NewsState) -> Literal["fetch_feed", "finish"]:
    return "finish" if state.get("stage") == "finish" else "fetch_feed"


def build_news_graph():
    builder = StateGraph(NewsState)
    builder.add_node("fetch_feed", fetch_feed)
    builder.add_node("parse_feed", parse_feed_node)
    builder.add_node("resolve_issues", resolve_issues)
    builder.add_node("next_source", next_source)
    builder.add_node("previous_source", previous_source)
    builder.add_node("save_results", save_results)
    builder.add_node("finish", finish)

    builder.add_edge(START, "fetch_feed")
    builder.add_edge("fetch_feed", "parse_feed")
    builder.add_conditional_edges("parse_feed", route_after_parse)
    builder.add_conditional_edges("resolve_issues", route_after_resolve)
    builder.add_conditional_edges("save_results", route_after_save)
    builder.add_conditional_edges("next_source", route_after_navigation)
    builder.add_conditional_edges("previous_source", route_after_navigation)
    builder.add_edge("finish", END)

    return builder.compile(checkpointer=InMemorySaver())
