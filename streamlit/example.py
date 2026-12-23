import streamlit as st
# from streamlit_custom_component import st_navbar
from st_navbar import st_navbar

st_navbar(
    logo_url="https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcTVy89NU_Ee3Z35KFWLoS8Fsl4Yb1p3A2UEsw&s",
    menu_items=[
        {"label": "Home", "link": "#home"},
        {"label": "Docs", "link": "#docs"},
        {"label": "GitHub", "link": "https://github.com", "newTab": True},
    ],
    # background_color="#212529",
    
    text_color="white",
    # custom_classes={
    #     "container": "navbar navbar-expand-lg navbar-dark bg-dark shadow-lg",
    #     "link": "nav-link text-info fw-semibold",
    # },
)
