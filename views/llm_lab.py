"""LLM Lab: placeholder page for the upcoming Ollama / hosted-model experiments."""

import streamlit as st

from ui.components import callout, empty_state, hero, section_title, steps

hero(
    eyebrow="Module · planned",
    title="LLM Lab",
    subtitle="Local models first with Ollama, then hosted models, all driven by the same LangGraph patterns.",
    chips=("Ollama", "LangChain", "Structured output", "Tools"),
)

empty_state("🧪", "Under construction", "This page is wired into the hub already. Build the graph, then replace this placeholder.")

callout("Before you start", "Install Ollama, then run “ollama pull llama3.2” and “ollama serve” in a terminal.")

section_title("Roadmap")
steps(
    [
        ("Talk to a local model", "ChatOllama + a single-node graph: messages in, reply out. Stream tokens with st.write_stream."),
        ("Remember the conversation", "Use MessagesState and a checkpointer keyed by thread_id, like the news graph."),
        ("Give it tools", "Bind tools (Wikipedia, the news archive in news.db) and add a ToolNode with a conditional edge."),
        ("Structured answers", "Return Pydantic models (see agent/runner.py) and render them as cards."),
        ("Swap the brain", "Make the model a setting: Ollama locally, a hosted model when you need more power."),
    ]
)
