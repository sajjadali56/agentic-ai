"""Example 1: the smallest useful LangGraph: state, two nodes, fixed edges.

Run:  pipenv run python docs/learning/examples/01_state_nodes_edges.py
"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class State(TypedDict):
    text: str
    steps: int


def shout(state: State) -> dict:
    # A node reads the whole state and returns ONLY the keys it changes.
    return {"text": state["text"].upper(), "steps": state["steps"] + 1}


def exclaim(state: State) -> dict:
    return {"text": state["text"] + "!", "steps": state["steps"] + 1}


builder = StateGraph(State)
builder.add_node("shout", shout)
builder.add_node("exclaim", exclaim)
builder.add_edge(START, "shout")
builder.add_edge("shout", "exclaim")
builder.add_edge("exclaim", END)
graph = builder.compile()

print("invoke ->", graph.invoke({"text": "hello graph", "steps": 0}))

print("stream (one update per node):")
for update in graph.stream({"text": "hi", "steps": 0}, stream_mode="updates"):
    print("  ", update)
