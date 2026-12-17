"""WasteWise dashboard: entry page.

Run with:
    streamlit run app/Home.py
"""

import streamlit as st
from components.bootstrap import ensure_src_on_path

ensure_src_on_path()

st.set_page_config(
    page_title="WasteWise",
    page_icon=":seedling:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("WasteWise")
st.markdown(
    "**Demand forecasting and food waste simulation for food supply chains.**  \n"
    "Weekly orders of 3,597 center-meal combinations are forecast one week ahead, and each "
    "forecast is turned into a stocking decision to estimate how much food would be wasted."
)

st.info(
    "Waste in this dashboard is **simulated** from a stocking policy, not measured: the dataset "
    "has no waste column. Prices are in the dataset's unknown price units."
)

st.subheader("Pages")
st.markdown(
    "- **Overview**: headline results\n"
    "- **Demand Explorer**: weekly demand by center, meal, category and region\n"
    "- **Forecast**: actual vs forecast per series and model metrics\n"
    "- **Waste Simulator**: choose a forecast and a buffer, see waste, stockouts and cost\n"
    "- **Model Insights**: feature importance, SHAP and errors by segment\n"
    "- **Methodology**: data, method, assumptions and limitations"
)

st.caption("Built by Muhammad Nabiel Yandra. Data: Kaggle Food Demand Forecasting.")
