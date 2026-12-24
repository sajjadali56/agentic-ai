"""Streamlit entry point for the Agentic AI Lab hub.

Run with:  pipenv run streamlit run app.py

This file only wires things together: page config, global styles and the
navigation built from ``ui/registry.py``. Page content lives in ``views/``.
"""

import streamlit as st

from ui.registry import sections
from ui.styles import apply_styles

st.set_page_config(page_title="Agentic AI Lab", page_icon="assets/icon.svg", layout="wide", initial_sidebar_state=240)
apply_styles()
st.logo("assets/logo.svg", icon_image="assets/icon.svg", size="large")

home = st.Page("views/home.py", title="Overview", icon=":material/dashboard:", default=True)

navigation: dict[str, list] = {"Hub": [home]}
for section, modules in sections().items():
    navigation[section] = [
        st.Page(m.script, title=m.title, icon=m.icon, url_path=m.key) for m in modules
    ]

st.navigation(navigation).run()
