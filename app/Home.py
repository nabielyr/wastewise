"""WasteWise dashboard entry point: page setup, language toggle and navigation.

Run with:
    streamlit run app/Home.py

This script runs on every page, so the language choice is kept while navigating. The page
content lives in ``app/views/``: a folder named ``pages`` would also trigger Streamlit's automatic
navigation, which bypasses this script when someone opens a direct link.
"""

import streamlit as st
from components.bootstrap import ensure_src_on_path
from components.errors import run_page
from components.i18n import language_selector, t
from components.layout import apply_layout

ensure_src_on_path()

st.set_page_config(
    page_title="WasteWise",
    page_icon=":seedling:",
    layout="wide",
    initial_sidebar_state="auto",  # open on desktop, closed on phones
)
apply_layout()
language_selector()

PAGES = ["home", "overview", "demand", "forecast", "simulator", "insights", "methodology"]
navigation = st.navigation(
    [
        st.Page(f"views/{name}.py", title=t(f"nav.{name}"), url_path=name, default=name == "home")
        for name in PAGES
    ]
)
run_page(navigation.run)

st.caption(t("app.footer"))
