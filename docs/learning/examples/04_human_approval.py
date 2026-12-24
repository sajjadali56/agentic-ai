"""Example 4: checkpointer + interrupt: pause for a human, inspect, resume.

Run:  pipenv run python docs/learning/examples/04_human_approval.py
"""

from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class State(TypedDict):
    draft: str
    status: str


def write_draft(state: State) -> dict:
    return {"draft": f"Summary: {state['draft']}"}


def approve(state: State) -> dict:
    # Everything above interrupt() re-runs on resume, so keep side effects below it.
    decision = interrupt({"question": "Publish this?", "draft": state["draft"]})
    return {"status": "published" if decision == "yes" else "rejected"}


builder = StateGraph(State)
builder.add_node("write_draft", write_draft)
builder.add_node("approve", approve)
builder.add_edge(START, "write_draft")
builder.add_edge("write_draft", "approve")
builder.add_edge("approve", END)
graph = builder.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "demo-1"}}
paused = graph.invoke({"draft": "three new ceasefire stories", "status": "new"}, config)
print("paused with:", paused["__interrupt__"][0].value)

snapshot = graph.get_state(config)
print("next node:  ", snapshot.next)
print("saved state:", snapshot.values)

final = graph.invoke(Command(resume="yes"), config)
print("resumed ->  ", final)
print("checkpoints:", len(list(graph.get_state_history(config))))
