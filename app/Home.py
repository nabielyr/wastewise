"""WasteWise dashboard: entry page.

Run with:
    streamlit run app/Home.py
"""

import streamlit as st
from components.bootstrap import ensure_src_on_path
from components.i18n import language_selector, t

ensure_src_on_path()

st.set_page_config(
    page_title="WasteWise",
    page_icon=":seedling:",
    layout="wide",
    initial_sidebar_state="expanded",
)
language_selector()

st.title("WasteWise")
st.markdown(f"**{t('app.tagline')}**  \n{t('home.intro')}")
st.info(t("home.simulated_note"))

st.subheader(t("home.pages_title"))
pages = ["overview", "demand", "forecast", "simulator", "insights", "methodology"]
st.markdown("\n".join(f"- {t(f'home.page.{page}')}" for page in pages))

st.caption(t("app.footer"))
