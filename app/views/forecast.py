"""Forecast: actual vs forecast orders for any slice, with error metrics per model."""

import pandas as pd
import streamlit as st
from components.charts import MODEL_COLORS, bar_chart, line_chart, model_label, show_chart
from components.data import load_predictions
from components.filters import filter_row
from components.i18n import t
from components.ui import csv_button, fmt_decimal, fmt_int, fmt_pct, table_view

from wastewise.models.evaluate import evaluate

MODELS = ["lgbm", "ridge", "ma4", "naive"]

st.title(t("nav.forecast"))
st.markdown(t("forecast.lead"))

split = st.segmented_control(
    t("forecast.period"),
    ["holdout", "validation"],
    default="holdout",
    format_func=lambda name: t(f"forecast.period.{name}"),
    help=t("forecast.period_help"),
)
rows = filter_row(
    load_predictions(split or "holdout"), ["category", "center_id", "meal_id"], key="forecast"
)
shown = st.pills(
    t("forecast.models"),
    MODELS,
    selection_mode="multi",
    default=["lgbm", "naive"],
    format_func=model_label,
)

columns = {"actual": "num_orders"} | {m: f"fc_{m}" for m in MODELS if m in shown}
weekly = rows.groupby("week")[["num_orders", *(f"fc_{m}" for m in MODELS)]].sum().reset_index()
st.subheader(t("forecast.chart_title"))
show_chart(
    line_chart(weekly, "week", columns, t("common.week"), t("common.orders")),
    key="forecast_lines",
)
table_view(
    pd.DataFrame(
        {t("common.week"): weekly["week"]}
        | {model_label(key): weekly[column].map(fmt_int) for key, column in columns.items()}
    )
)

csv_button(rows, f"wastewise_forecast_{split or 'holdout'}.csv")

st.subheader(t("forecast.metrics_title"))
scores = pd.DataFrame({m: evaluate(rows["num_orders"], rows[f"fc_{m}"]) for m in MODELS}).T
best = scores["WAPE"].idxmin()
st.markdown(
    t(
        "forecast.metrics_text",
        rows=fmt_int(len(rows)),
        best=model_label(best),
        wape=fmt_pct(scores.loc[best, "WAPE"]),
        naive=fmt_pct(scores.loc["naive", "WAPE"]),
    )
)
left, right = st.columns(2, gap="large")
with left:
    show_chart(
        bar_chart(
            [model_label(m) for m in MODELS],
            (100 * scores["WAPE"]).tolist(),
            t("forecast.wape_axis"),
            text=[fmt_pct(value) for value in scores["WAPE"]],
            colors=[MODEL_COLORS[m] for m in MODELS],
        ),
        key="forecast_wape",
    )
with right:
    st.dataframe(
        pd.DataFrame(
            {
                t("common.model"): [model_label(m) for m in MODELS],
                "WAPE": scores["WAPE"].map(fmt_pct).tolist(),
                "MAE": scores["MAE"].map(fmt_int).tolist(),
                "RMSLE": [fmt_decimal(value) for value in scores["RMSLE"]],
                "Bias": [fmt_pct(value, signed=True) for value in scores["bias_pct"]],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(t("forecast.metrics_help"))
