import streamlit as st


def apply_styles() -> None:
    st.markdown(
        """
        <style>
          .stApp { background: #f4f5f7; color: #20242c; }
          .block-container { max-width: 1280px; padding-top: 1.25rem; }
          section[data-testid="stSidebar"] { background: #20242c; color: #ffffff; }
          section[data-testid="stSidebar"] * { color: #ffffff !important; }
          section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #cbd0d8 !important; }

          .brand-row { display:flex; align-items:center; margin-bottom:18px; }
          .brand-mark {
            width:48px; height:48px; display:grid; place-items:center;
            border-radius:14px; background:#d97745; color:white;
            font:700 24px Georgia, serif;
          }
          .brand-title { color:#20242c; font:700 38px Georgia, serif; line-height:1; }
          .brand-subtitle { color:#686f7d; font-size:14px; margin-top:7px; }

          [data-testid="stMetric"] {
            background:#ffffff; border:1px solid #dedfe4; border-radius:14px;
            padding:14px 16px; box-shadow:0 5px 18px rgba(32,36,44,.05);
          }
          [data-testid="stMetricLabel"], [data-testid="stMetricValue"] { color:#20242c !important; }
          [data-testid="stMetricLabel"] { font-weight:600; }

          .section-heading { color:#20242c; font-family:Georgia, serif; margin:8px 0 18px; }
          .issue-panel { background:#fff4e8; border:1px solid #edbd90; border-radius:12px; padding:14px; color:#20242c; margin:12px 0; }
          .issue-panel * { color:#20242c !important; }
          [data-testid="stExpander"] { border-top:1px solid #eceef2; margin-top:12px; }
          [data-baseweb="tab-list"] { gap:4px; }
          [data-baseweb="tab"] { color:#606774; }
          [data-baseweb="tab"][aria-selected="true"] { color:#20242c; border-bottom-color:#d97745; }
          [data-testid="stTextInput"] input { background:white; color:#20242c; }
        </style>
        """,
        unsafe_allow_html=True,
    )
