"""Landing page: what WasteWise is and what each page answers."""

import streamlit as st
from components.i18n import t

st.title("WasteWise")
st.markdown(f"**{t('app.tagline')}**  \n{t('home.intro')}")
st.info(t("home.simulated_note"))

st.subheader(t("home.pages_title"))
pages = ["overview", "demand", "forecast", "simulator", "insights", "methodology"]
st.markdown("\n".join(f"- {t(f'home.page.{page}')}" for page in pages))
