"""Example 2: overwrite vs reducer. Why history lists need care.

Run:  pipenv run python docs/learning/examples/02_reducers.py
"""

import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph


class Overwrite(TypedDict):
    log: list[str]                                  # default: last writer wins


class Append(TypedDict):
    log: Annotated[list[str], operator.add]         # reducer: old + new


def first(state) -> dict:
    return {"log": ["first ran"]}


def second(state) -> dict:
    return {"log": ["second ran"]}


def build(schema):
    builder = StateGraph(schema)
    builder.add_node("first", first)
    builder.add_node("second", second)
    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)
    return builder.compile()


print("without reducer:", build(Overwrite).invoke({"log": ["start"]}))
print("with reducer:   ", build(Append).invoke({"log": ["start"]}))
