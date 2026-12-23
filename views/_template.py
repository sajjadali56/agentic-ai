"""Starter for a new hub module. Copy this file, then register it.

    1. cp views/_template.py views/my_module.py
    2. Add a Module(...) entry in ui/registry.py pointing at "views/my_module.py"
    3. Put the graph / business logic in its own package (like news_briefing/),
       keep this file for presentation only.
    4. Prefix session-state keys with the module key, e.g. "my_module.state".
    5. Add a section to docs/learning/handbook.tex describing what you learned.
"""

import streamlit as st

from ui.components import empty_state, hero, section_title, sidebar_label

hero(eyebrow="Module · new", title="My Module", subtitle="One sentence about what this module demonstrates.")

with st.sidebar:
    sidebar_label("Controls")
    st.button("Run", type="primary", width="stretch")

section_title("Results")
empty_state("✨", "Nothing here yet", "Wire up your graph and render its output here.")
