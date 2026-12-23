"""Entry point for the multi-source LangGraph news scraping example.

Run from the project directory:
    python -m learn_langgraph.graph

RSS/Atom is used instead of scraping complete news pages. Publishers expose
these feeds as a structured, lower-friction source format.
"""

from langgraph.types import Command

from learn_langgraph.graph_builder import build_news_graph


def resume_from_interrupt(graph, config, state) -> None:
    while True:
        interrupts = state.get("__interrupt__", [])
        if not interrupts:
            return

        payload = interrupts[0].value
        print("\nHuman input required:")
        print(f"Source: {payload.get('source')}")
        print(f"Issues: {payload.get('issues')}")

        decision = input("Choose retry, skip, or stop: ").strip().lower()
        while decision not in {"retry", "skip", "stop"}:
            decision = input("Please enter retry, skip, or stop: ").strip().lower()

        state = graph.invoke(Command(resume=decision), config)


if __name__ == "__main__":
    graph = build_news_graph()
    config = {"configurable": {"thread_id": "news-learning-run"}}

    state = graph.invoke(
        {
            "source_index": 0,
            "stage": "next",
            "articles": [],
            "issues": [],
            "history": [],
        },
        config,
    )

    interrupts = state.get("__interrupt__", [])
    if interrupts:
        resume_from_interrupt(graph, config, state)
