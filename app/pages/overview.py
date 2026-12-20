"""Overview: the project's answer in four numbers, two charts and a short story."""

import pandas as pd
import streamlit as st
from components.charts import (
    MODEL_COLORS,
    MODEL_OF_POLICY,
    bar_chart,
    line_chart,
    model_label,
    show_chart,
)
from components.data import load_demand, load_predictions, load_summary
from components.i18n import t
from components.ui import Kpi, fmt_compact, fmt_int, fmt_pct, kpi_row, table_view

summary = load_summary()
demand = load_demand()
holdout = load_predictions("holdout")

st.title(t("nav.overview"))
st.markdown(t("overview.lead"))

series = demand.groupby(["center_id", "meal_id"], observed=True).ngroups
weeks = demand["week"].nunique()
kpi_row(
    [
        Kpi(
            t("overview.kpi.orders"),
            fmt_compact(demand["num_orders"].astype("int64").sum()),
            t("overview.kpi.orders_caption", weeks=weeks, series=fmt_int(series)),
        ),
        Kpi(
            t("overview.kpi.error"),
            fmt_pct(summary["wape"]["lgbm"]),
            t("overview.kpi.error_caption", naive=fmt_pct(summary["wape"]["naive"])),
            help=t("help.wape"),
        ),
        Kpi(
            t("overview.kpi.waste"),
            fmt_pct(-summary["waste_cut_vs_naive"]["lightgbm"], signed=True),
            t("overview.kpi.waste_caption"),
            help=t("help.equal_service"),
        ),
        Kpi(
            t("overview.kpi.rolling"),
            fmt_pct(-summary["waste_cut_vs_naive_rolling"]["lightgbm"], signed=True),
            t(
                "overview.kpi.rolling_caption",
                fill=fmt_pct(summary["fill_rate_rolling"]["lightgbm"]),
                naive=fmt_pct(summary["fill_rate_rolling"]["naive"]),
            ),
            help=t("help.rolling"),
        ),
    ],
)

left, right = st.columns(2, gap="large")
with left:
    st.subheader(t("overview.waste_title"))
    st.caption(t("overview.waste_caption"))
    waste = pd.Series(summary["waste_portions"])
    keys = [MODEL_OF_POLICY[policy] for policy in waste.index]
    show_chart(
        bar_chart(
            [model_label(key) for key in keys],
            waste.tolist(),
            t("common.waste_portions"),
            text=[fmt_compact(value) for value in waste],
            colors=[MODEL_COLORS[key] for key in keys],
            height=300,
        ),
        key="overview_waste",
    )
    table_view(
        pd.DataFrame(
            {
                t("common.model"): [model_label(key) for key in keys],
                t("common.waste_portions"): [fmt_int(value) for value in waste],
                t("common.buffer"): [
                    fmt_pct(summary["buffer"][policy], signed=True) for policy in waste.index
                ],
            }
        )
    )
with right:
    st.subheader(t("overview.forecast_title"))
    st.caption(t("overview.forecast_caption"))
    weekly = holdout.groupby("week")[["num_orders", "fc_naive", "fc_lgbm"]].sum().reset_index()
    show_chart(
        line_chart(
            weekly,
            "week",
            {"actual": "num_orders", "naive": "fc_naive", "lgbm": "fc_lgbm"},
            t("common.week"),
            t("common.orders"),
            height=300,
        ),
        key="overview_forecast",
    )
    table_view(
        pd.DataFrame(
            {
                t("common.week"): weekly["week"],
                model_label("actual"): weekly["num_orders"].map(fmt_int),
                model_label("naive"): weekly["fc_naive"].map(fmt_int),
                model_label("lgbm"): weekly["fc_lgbm"].map(fmt_int),
            }
        )
    )

st.subheader(t("overview.story_title"))
st.markdown(t("overview.story"))
