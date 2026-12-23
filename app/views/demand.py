"""Demand Explorer: weekly orders and their breakdown for any slice of the network."""

import pandas as pd
import streamlit as st
from components.charts import bar_chart, line_chart, show_chart
from components.data import load_demand
from components.filters import filter_row
from components.i18n import t
from components.ui import Kpi, csv_button, fmt_compact, fmt_int, fmt_pct, kpi_row, table_view

TOP_N = 15

st.title(t("nav.demand"))
st.markdown(t("demand.lead"))

rows = filter_row(
    load_demand(), ["region_code", "center_type", "center_id", "category", "meal_id"], key="demand"
)
orders = rows["num_orders"].astype("int64")
weekly = orders.groupby(rows["week"]).sum().rename("orders").reset_index()
promoted = (rows["emailer_for_promotion"] == 1) | (rows["homepage_featured"] == 1)

kpi_row(
    [
        Kpi(t("demand.kpi.total"), fmt_compact(orders.sum())),
        Kpi(t("demand.kpi.weekly"), fmt_compact(weekly["orders"].mean())),
        Kpi(
            t("demand.kpi.series"),
            fmt_int(rows.groupby(["center_id", "meal_id"], observed=True).ngroups),
        ),
        Kpi(
            t("demand.kpi.promoted"),
            fmt_pct(orders[promoted].sum() / orders.sum()),
            help=t("demand.kpi.promoted_help"),
        ),
    ]
)

csv_button(rows, "wastewise_demand.csv")

st.subheader(t("demand.trend_title"))
show_chart(
    line_chart(weekly, "week", {"actual": "orders"}, t("common.week"), t("common.orders")),
    key="demand_trend",
)
table_view(
    pd.DataFrame(
        {t("common.week"): weekly["week"], t("common.orders"): weekly["orders"].map(fmt_int)}
    )
)

st.subheader(t("demand.breakdown_title"))
dimension = st.selectbox(
    t("demand.breakdown_by"),
    ["category", "cuisine", "region_code", "center_type", "center_id", "meal_id"],
    format_func=lambda column: t(f"filter.{column}"),
)
breakdown = orders.groupby(rows[dimension], observed=True).sum().sort_values(ascending=False)
share = breakdown / breakdown.sum()
if len(breakdown) > TOP_N:
    st.caption(t("demand.top_n", shown=TOP_N, total=len(breakdown)))
top = breakdown.head(TOP_N)
show_chart(
    bar_chart(
        [str(label) for label in top.index],
        top.tolist(),
        t("common.orders"),
        text=[f"{fmt_compact(top[i])} ({fmt_pct(share[i])})" for i in top.index],
    ).update_yaxes(type="category"),
    key="demand_breakdown",
)
table_view(
    pd.DataFrame(
        {
            t(f"filter.{dimension}"): [str(label) for label in breakdown.index],
            t("common.orders"): breakdown.map(fmt_int).tolist(),
            t("common.share"): share.map(fmt_pct).tolist(),
        }
    )
)
