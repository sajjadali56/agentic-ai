"""Overview page: a showcase of every module in the registry."""

import streamlit as st

from ui.components import hero, module_card, section_title, stat_tiles
from ui.registry import MODULES

hero(
    eyebrow="Agentic AI · learning portfolio",
    title="Build agents you can see thinking.",
    subtitle=(
        "A growing collection of LangGraph and RAG experiments with a clean Streamlit front end. "
        "Each project is a self-contained module: the logic, a view, and notes on how it works."
    ),
    chips=("LangGraph", "RAG", "Streamlit", "Human-in-the-loop", "Ollama next"),
)

live = sum(m.status == "live" for m in MODULES)
stat_tiles(
    [
        ("Modules", len(MODULES), "registered in ui/registry.py"),
        ("Live", live, "ready to run"),
        ("In the pipeline", len(MODULES) - live, "beta or planned"),
        ("Handbook", "PDF", "docs/learning"),
    ]
)

section_title("Projects", "Click a title or the button to open a project")
columns = st.columns(3, gap="medium")
for index, module in enumerate(MODULES):
    with columns[index % 3]:
        module_card(module)
