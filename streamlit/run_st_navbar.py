import streamlit as st
from st_navbar import st_navbar

st.set_page_config(
    layout="wide",
    initial_sidebar_state="expanded",
    page_title="My End Of Service App",
    page_icon="🎉",
    menu_items={
        "Get Help": "https://www.extremelycoolapp.com/help",
        "Report a bug": "https://www.extremelycoolapp.com/bug",
        "About": "# This is a header. This is an *extremely* cool app!",
    },
)

st_navbar(
    logo_url="https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcTVy89NU_Ee3Z35KFWLoS8Fsl4Yb1p3A2UEsw&s",
    menu_items=[
        {"label": "Home", "link": "/routes/main_page.py"},
        {"label": "Docs", "link": "/routes/page_2.py"},
        {"label": "Page 3", "link": "/routes/page_3.py"},
        {"label": "GitHub", "link": "https://github.com", "newTab": True},
    ],
    background_color="#212529",
    
    text_color="white",
    
    custom_classes={
        "container": "navbar navbar-expand-lg navbar-light bg-light shadow-lg",
        "link": "nav-link text-info fw-semibold",
    },
)
