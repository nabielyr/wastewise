"""Methodology: data, method, assumptions, limitations and links."""

import streamlit as st
from components.i18n import t

from wastewise.simulation.costs import DEFAULT_ASSUMPTIONS

REPO = "https://github.com/nabielyr/wastewise"
DATASET = "https://www.kaggle.com/datasets/kannanaikkal/food-demand-forecasting"
PORTFOLIO = "https://nabielyr.github.io"

st.title(t("nav.methodology"))
st.markdown(t("methodology.lead"))

for section in ("data", "forecast", "testing", "simulation", "limits"):
    st.subheader(t(f"methodology.{section}_title"))
    st.markdown(
        t(
            f"methodology.{section}",
            ratio=f"{DEFAULT_ASSUMPTIONS.ingredient_cost_ratio:.0%}",
            kg=f"{1000 * DEFAULT_ASSUMPTIONS.kg_per_portion:.0f}",
        )
    )

st.subheader(t("methodology.links_title"))
st.markdown(
    f"- [{t('methodology.link_code')}]({REPO})\n"
    f"- [{t('methodology.link_method')}]({REPO}/blob/main/docs/methodology.md)\n"
    f"- [{t('methodology.link_decisions')}]({REPO}/blob/main/docs/decisions.md)\n"
    f"- [{t('methodology.link_data')}]({DATASET})\n"
    f"- [{t('methodology.link_portfolio')}]({PORTFOLIO})"
)
