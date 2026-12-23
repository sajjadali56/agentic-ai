"""Entry point for the multi-source LangGraph news scraping example.

Run from the project directory:
    python -m learn_langgraph.graph

RSS/Atom is used instead of scraping complete news pages. Publishers expose
these feeds as a structured, lower-friction source format.
"""

from learn_langgraph.graph_builder import build_news_graph


if __name__ == "__main__":
    graph = build_news_graph()
    graph.invoke(
        {
            "source_index": 0,
            "stage": "next",
            "articles": [],
            "issues": [],
            "history": [],
        }
    )
