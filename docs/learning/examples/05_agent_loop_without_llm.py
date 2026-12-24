"""Example 5: the agent loop (think -> act -> observe) with a rule-based "brain".

The structure is exactly what an LLM agent uses; only `decide()` would be an
LLM call. Tools are real: one searches the news archive with BM25.
The loop has an execution limit and a stop condition.

Run:  pipenv run python docs/learning/examples/05_agent_loop_without_llm.py
"""

import sys
from pathlib import Path
from typing import Annotated, Literal, TypedDict
import operator

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from langgraph.graph import END, START, StateGraph  # noqa: E402

from archive_search.bm25 import BM25Index  # noqa: E402
from archive_search.chunking import chunk_documents  # noqa: E402
from archive_search.documents import load_news_documents  # noqa: E402
from news_briefing.nodes import DATABASE_PATH  # noqa: E402

INDEX = BM25Index(chunk_documents(load_news_documents(DATABASE_PATH)))
MAX_STEPS = 4


# ---------------------------------------------------------------- tools
def search_archive(query: str) -> str:
    hits = INDEX.search(query, top_k=2)
    return " | ".join(h.chunk.metadata["title"][:60] for h in hits) or "nothing found"


def count_words(text: str) -> str:
    return str(len(text.split()))


TOOLS = {"search_archive": search_archive, "count_words": count_words}


# ---------------------------------------------------------------- state
class State(TypedDict):
    question: str
    steps: Annotated[list[str], operator.add]     # the scratchpad: thoughts, actions, observations
    action: dict
    answer: str


def decide(state: State) -> dict:
    """THINK. An LLM would read the scratchpad and pick a tool or answer."""
    done = [s for s in state["steps"] if s.startswith("observe")]
    if not done:
        action = {"tool": "search_archive", "input": state["question"]}
    elif len(done) == 1:
        action = {"tool": "count_words", "input": done[0]}
    else:
        action = {"tool": "final", "input": f"Found: {done[0].split(': ', 1)[1]}"}
    return {"action": action, "steps": [f"think: use {action['tool']}"]}


def act(state: State) -> dict:
    """ACT + OBSERVE: run the chosen tool and record what came back."""
    tool, arg = state["action"]["tool"], state["action"]["input"]
    return {"steps": [f"observe {tool}: {TOOLS[tool](arg)}"]}


def finish(state: State) -> dict:
    return {"answer": state["action"]["input"]}


def route(state: State) -> Literal["act", "finish"]:
    if state["action"]["tool"] == "final" or len(state["steps"]) >= 2 * MAX_STEPS:
        return "finish"
    return "act"


builder = StateGraph(State)
builder.add_node("decide", decide)
builder.add_node("act", act)
builder.add_node("finish", finish)
builder.add_edge(START, "decide")
builder.add_conditional_edges("decide", route)
builder.add_edge("act", "decide")                 # the loop: observe, then think again
builder.add_edge("finish", END)
graph = builder.compile()

result = graph.invoke({"question": "ceasefire talks", "steps": [], "action": {}, "answer": ""})
for step in result["steps"]:
    print(step)
print("ANSWER:", result["answer"])
