"""Overview page: a showcase of every module in the registry."""

import streamlit as st

from ui.components import hero, module_card, section_title, stat_tiles
from ui.registry import MODULES

hero(
    eyebrow="Agentic AI · learning portfolio",
    title="Build agents you can see thinking.",
    subtitle=(
        "A growing collection of LangGraph experiments with a clean Streamlit front end. "
        "Each project is a self-contained module: a graph, a view, and notes on how it works."
    ),
    chips=("LangGraph", "Streamlit", "Ollama next", "Human-in-the-loop"),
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

section_title("Projects", "Click a card's button to open it")
columns = st.columns(3)
for index, module in enumerate(MODULES):
    with columns[index % 3]:
        module_card(module)
        st.page_link(module.script, label=f"Open {module.title}", icon=":material/arrow_forward:")
