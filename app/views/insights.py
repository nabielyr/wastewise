"""Model Insights: what the model relies on and where its errors are."""

import re

import pandas as pd
import streamlit as st
from components.charts import bar_chart, dot_chart, model_label, show_chart
from components.data import load_report, load_summary
from components.i18n import t
from components.ui import fmt_pct, table_view

MODELS = ["naive", "ridge", "lgbm"]
TOP_FEATURES = 12


def feature_label(name: str) -> str:
    """Readable name of a model input, e.g. orders_lag2 -> 'Orders 2 weeks ago'."""
    if name != "orders_lag1" and (match := re.fullmatch(r"orders_lag(\d+)", name)):
        return t("feature.lag", k=match[1])
    if match := re.fullmatch(r"orders_roll(\d+)_(\w+)", name):
        return t("feature.roll", w=match[1], stat=t(f"stat.{match[2]}"))
    return t(f"feature.{name}")


def error_section(labels: list[str], errors: pd.DataFrame, group_title: str, key: str) -> None:
    """Dot chart of WAPE per group and model, with the numbers as a table."""
    show_chart(
        dot_chart(labels, {m: (100 * errors[m]).tolist() for m in MODELS}, t("forecast.wape_axis")),
        key=key,
    )
    table_view(
        pd.DataFrame(
            {group_title: labels}
            | {model_label(m): [fmt_pct(value) for value in errors[m]] for m in MODELS}
        )
    )


st.title(t("nav.insights"))
st.markdown(t("insights.lead"))

st.subheader(t("insights.drivers_title"))
st.markdown(t("insights.drivers_text"))
measure = st.segmented_control(
    t("insights.measure"),
    ["shap", "gain"],
    default="shap",
    format_func=lambda name: t(f"insights.measure.{name}"),
    help=t("insights.measure_help"),
)
if measure == "gain":
    drivers = load_report("feature_importance.csv").set_index("feature")["gain_share"]
else:
    drivers = load_report("shap_summary.csv").set_index("feature")["share"]
labels = [feature_label(name) for name in drivers.index]
show_chart(
    bar_chart(
        labels[:TOP_FEATURES],
        (100 * drivers[:TOP_FEATURES]).tolist(),
        t("insights.share_axis"),
        text=[fmt_pct(value) for value in drivers[:TOP_FEATURES]],
    ),
    key="insights_drivers",
)
table_view(
    pd.DataFrame(
        {t("insights.input"): labels, t("common.share"): [fmt_pct(value, 2) for value in drivers]}
    )
)

st.subheader(t("insights.category_title"))
categories = load_report("errors_by_category.csv")
st.markdown(
    t(
        "insights.category_text",
        wins=int((categories["lgbm"] < categories["ridge"]).sum()),
        total=len(categories),
    )
)
error_section(
    categories["category"].tolist(), categories, t("filter.category"), "insights_category"
)

st.subheader(t("insights.volume_title"))
st.markdown(t("insights.volume_text"))
volume = load_report("errors_by_volume.csv").query("volume != 'new'")
error_section(
    [t(f"volume.{name}") for name in volume["volume"]],
    volume.rename(columns={f"{m}_WAPE": m for m in MODELS}),
    t("insights.group"),
    "insights_volume",
)

st.subheader(t("insights.cv_title"))
folds = load_report("cv_model_comparison.csv").pivot(index="fold", columns="model", values="WAPE")
folds = folds.loc[sorted(folds.index, key=lambda fold: int(fold.split("-")[0]))]
wape = load_summary()["wape"]
st.markdown(
    t(
        "insights.cv_text",
        ridge=fmt_pct(wape["ridge"]),
        lgbm=fmt_pct(wape["lgbm"]),
        wins=int((folds["lgbm"] < folds["ridge"]).sum()),
        total=len(folds),
    )
)
error_section(
    [t("insights.weeks", fold=fold) for fold in folds.index],
    folds,
    t("common.week"),
    "insights_cv",
)
