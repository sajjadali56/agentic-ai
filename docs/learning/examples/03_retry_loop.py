"""Example 3: a conditional edge that loops: failure recovery with an execution limit.

A "flaky tool" fails twice, then works. The router retries until success or
until MAX_ATTEMPTS is reached. Loops plus a hard limit are the backbone of
every agent: an agent is essentially a loop that must know when to stop.

Run:  pipenv run python docs/learning/examples/03_retry_loop.py
"""

from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

MAX_ATTEMPTS = 4


class State(TypedDict):
    attempts: int
    result: str
    error: str
    succeed_on: int      # demo knob. Keys missing from the schema are silently dropped!


def call_tool(state: State) -> dict:
    attempt = state["attempts"] + 1
    if attempt < state["succeed_on"]:          # deterministic "flakiness" for the demo
        return {"attempts": attempt, "error": f"timeout on attempt {attempt}", "result": ""}
    return {"attempts": attempt, "error": "", "result": f"data fetched on attempt {attempt}"}


def give_up(state: State) -> dict:
    return {"result": f"gave up after {state['attempts']} attempts ({state['error']})"}


def route(state: State) -> Literal["call_tool", "give_up", "__end__"]:
    if not state["error"]:
        return "__end__"                               # success
    if state["attempts"] >= MAX_ATTEMPTS:
        return "give_up"                               # execution limit reached
    return "call_tool"                                 # loop back and retry


builder = StateGraph(State)
builder.add_node("call_tool", call_tool)
builder.add_node("give_up", give_up)
builder.add_edge(START, "call_tool")
builder.add_conditional_edges("call_tool", route)
builder.add_edge("give_up", END)
graph = builder.compile()

print(graph.invoke({"attempts": 0, "result": "", "error": "", "succeed_on": 3}))
print(graph.invoke({"attempts": 0, "result": "", "error": "", "succeed_on": 99}))
