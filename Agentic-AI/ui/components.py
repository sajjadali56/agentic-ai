import html

import pandas as pd
import streamlit as st


def brand_header() -> None:
    st.markdown(
        """
        <div class="brand-row">
          <div class="brand-mark">DG</div>
          <div>
            <div class="brand-title">The Daily Graph</div>
            <div class="brand-subtitle">Independent RSS briefing • LangGraph workflow • Local SQLite archive</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _escape(value) -> str:
    return html.escape("" if value is None else str(value))


def article_card(row: pd.Series) -> None:
    source = _escape(row["source"])
    title = _escape(row["title"])
    published = _escape(row["published"] or "Publication date unavailable")

    with st.container(border=True):
        st.markdown(
            f"""
            <div style="margin-bottom:10px;">
              <span style="color:#9a4f2d;background:#fff1e8;border-radius:999px;padding:5px 9px;font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.08em;">{source}</span>
            </div>
            <div style="color:#20242c;font-family:Georgia,serif;font-size:26px;line-height:1.12;font-weight:700;margin-bottom:9px;">{title}</div>
            <div style="color:#777e8c;font-size:12px;margin-bottom:8px;">{published}</div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("Read summary"):
            summary = str(row["summary"] or "").strip()
            st.write(summary or "No summary was provided by this feed.")
        st.link_button("Read full story", str(row["link"]), use_container_width=True)
