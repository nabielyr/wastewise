"""Waste Simulator: turn a forecast and a buffer into waste, unmet demand and cost."""

import pandas as pd
import streamlit as st
from components.charts import MODEL_OF_POLICY, model_label, show_chart, tradeoff_chart
from components.data import load_predictions
from components.filters import filter_row
from components.i18n import t
from components.ui import Kpi, csv_button, fmt_compact, fmt_pct, kpi_row, table_view

from wastewise.simulation.costs import DEFAULT_ASSUMPTIONS, CostAssumptions, add_waste_costs
from wastewise.simulation.inventory import simulate_policy
from wastewise.simulation.kpis import simulation_kpis
from wastewise.simulation.optimize import buffer_for_target
from wastewise.simulation.policies import POLICIES, tradeoff_curve

MAX_BUFFER = 20.0  # 2,000% extra stock; beyond this a comparison says nothing useful

st.title(t("nav.simulator"))
st.markdown(t("simulator.lead"))

rows = filter_row(load_predictions("holdout"), ["category", "center_type", "center_id"], key="sim")


def find_buffer(name: str, target: float) -> float | None:
    """Smallest buffer that serves ``target`` of demand, or None if no sensible buffer does."""
    try:
        return buffer_for_target(rows, POLICIES[name], target, lo=-0.9, hi=MAX_BUFFER)
    except ValueError:
        return None


policy_slot, mode_slot, value_slot = st.columns(3)
policy = policy_slot.selectbox(
    t("simulator.policy"),
    ["lightgbm", "ridge", "moving average (4w)", "naive"],
    format_func=lambda name: model_label(MODEL_OF_POLICY[name]),
)
mode = mode_slot.radio(
    t("simulator.mode"),
    ["service", "buffer"],
    format_func=lambda name: t(f"simulator.mode.{name}"),
)
if mode == "service":
    target = value_slot.slider(t("simulator.target"), 80, 99, 95, format="%d%%") / 100
    buffer = find_buffer(policy, target)
    if buffer is None:
        st.warning(t("simulator.unreachable"))
        st.stop()
else:
    buffer = value_slot.slider(t("common.buffer"), -30, 150, 40, step=5, format="%d%%") / 100

with st.expander(t("simulator.costs")):
    st.caption(t("simulator.costs_note"))
    ratio_slot, weight_slot, currency_slot = st.columns(3)
    assumptions = CostAssumptions(
        ingredient_cost_ratio=ratio_slot.slider(
            t("simulator.cost_ratio"),
            10,
            60,
            int(100 * DEFAULT_ASSUMPTIONS.ingredient_cost_ratio),
            format="%d%%",
        )
        / 100,
        kg_per_portion=weight_slot.number_input(
            t("simulator.kg"), 0.05, 2.0, DEFAULT_ASSUMPTIONS.kg_per_portion, 0.05
        ),
        price_to_currency=currency_slot.number_input(
            t("simulator.currency"), min_value=0.01, value=1.0, help=t("simulator.currency_help")
        ),
    )

simulated = simulate_policy(rows, POLICIES[policy], buffer)
result = simulation_kpis(simulated, assumptions)
kpi_row(
    [
        Kpi(
            t("simulator.kpi.served"),
            fmt_pct(result["fill_rate"]),
            t("simulator.kpi.served_caption", buffer=fmt_pct(buffer, signed=True)),
        ),
        Kpi(
            t("common.waste_portions"),
            fmt_compact(result["waste"]),
            t("simulator.kpi.waste_caption", rate=fmt_pct(result["waste_rate"])),
        ),
        Kpi(
            t("simulator.kpi.unmet"),
            fmt_compact(result["stockout"]),
            t("simulator.kpi.unmet_caption", rate=fmt_pct(result["stockout_rate"])),
        ),
        Kpi(
            t("simulator.kpi.cost"),
            fmt_compact(result["waste_cost"]),
            t("simulator.kpi.cost_caption", kg=fmt_compact(result["waste_kg"])),
        ),
    ]
)

if policy != "naive":
    naive_buffer = find_buffer("naive", result["fill_rate"])
    if naive_buffer is None:
        st.info(t("simulator.no_match"))
    else:
        naive = simulation_kpis(simulate_policy(rows, POLICIES["naive"], naive_buffer), assumptions)
        change = result["waste"] / naive["waste"] - 1 if naive["waste"] else 0.0
        st.success(
            t(
                "simulator.versus" if change < 0 else "simulator.versus_worse",
                naive_waste=fmt_compact(naive["waste"]),
                naive_buffer=fmt_pct(naive_buffer, signed=True),
                change=fmt_pct(abs(change)),
                model=model_label(MODEL_OF_POLICY[policy]),
            )
        )

csv_button(add_waste_costs(simulated, assumptions), "wastewise_simulation.csv")

st.subheader(t("simulator.curve_title"))
st.markdown(t("simulator.curve_text"))
curve = tradeoff_curve(rows)
show_chart(tradeoff_chart(curve, (policy, result)), key="simulator_curve")
table_view(
    pd.DataFrame(
        {
            t("common.model"): curve["policy"].map(MODEL_OF_POLICY).map(model_label),
            t("common.buffer"): [fmt_pct(value, 0, signed=True) for value in curve["buffer"]],
            t("simulator.kpi.served"): curve["fill_rate"].map(fmt_pct),
            t("simulator.curve_y"): curve["waste_vs_demand"].map(fmt_pct),
        }
    )
)
