"""Starter for a new hub module. Copy this file, then register it.

    1. cp views/_template.py views/my_module.py
    2. Add a Module(...) entry in ui/registry.py pointing at "views/my_module.py"
    3. Put the graph / business logic in its own package (like news_briefing/),
       keep this file for presentation only.
    4. Prefix session-state keys with the module key, e.g. "my_module.state".
    5. Add a section to docs/learning/handbook.tex describing what you learned.
"""

import streamlit as st

from ui.components import control_panel, empty_state, hero, section_title, status_strip

hero(eyebrow="Module · new", title="My Module", subtitle="One sentence about what this module demonstrates.", docked=True)

# Inputs live on the page, never in the sidebar (that is for navigation).
with control_panel("my_module"):
    left, right = st.columns([4, 1], vertical_alignment="center")
    left.text_input("Input", placeholder="What should it do?", label_visibility="collapsed", icon=":material/search:")
    right.button("Run", type="primary", width="stretch")
    status_strip([(0, "runs so far")])

section_title("Results")
empty_state("✨", "Nothing here yet", "Wire up your graph and render its output here.")
