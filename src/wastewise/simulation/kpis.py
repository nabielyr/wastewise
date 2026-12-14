"""KPIs that summarise a stocking simulation.

Definitions (all from the simulated columns, in portions unless stated):

- waste_rate          = waste / stock      share of prepared portions that were thrown away
- waste_vs_demand     = waste / demand     waste relative to what customers wanted
- stockout_rate       = stockout / demand  share of demand that could not be served
- fill_rate           = served / demand    = 1 - stockout_rate (volume service level)
- cycle_service_level = share of center-meal-weeks with no stockout at all
"""

from __future__ import annotations

import pandas as pd

from wastewise.config import TARGET_COL
from wastewise.simulation.costs import DEFAULT_ASSUMPTIONS, CostAssumptions, add_waste_costs


def simulation_kpis(
    sim: pd.DataFrame,
    assumptions: CostAssumptions | None = DEFAULT_ASSUMPTIONS,
    actual_col: str = TARGET_COL,
) -> dict[str, float]:
    """Aggregate KPIs of a simulation result (output of ``simulate_policy``).

    Cost and weight are included when ``assumptions`` is given and the data has checkout prices.
    """
    demand = float(sim[actual_col].astype("float64").sum())
    stock = float(sim["stock"].sum())
    waste = float(sim["waste"].sum())
    stockout = float(sim["stockout"].sum())
    served = float(sim["served"].sum())
    if demand <= 0:
        raise ValueError("total demand must be positive")
    kpis = {
        "rows": float(len(sim)),
        "demand": demand,
        "stock": stock,
        "served": served,
        "waste": waste,
        "stockout": stockout,
        "waste_rate": waste / stock if stock else 0.0,
        "waste_vs_demand": waste / demand,
        "stockout_rate": stockout / demand,
        "fill_rate": served / demand,
        "cycle_service_level": float((sim["stockout"] == 0).mean()),
    }
    if assumptions is not None and "checkout_price" in sim:
        costed = add_waste_costs(sim, assumptions)
        kpis["waste_cost"] = float(costed["waste_cost"].sum())
        kpis["waste_kg"] = float(costed["waste_kg"].sum())
    return kpis


def kpis_by(
    sim: pd.DataFrame,
    by: str | list[str],
    assumptions: CostAssumptions | None = DEFAULT_ASSUMPTIONS,
) -> pd.DataFrame:
    """``simulation_kpis`` per group (e.g. per week or per category)."""
    rows = [
        {"group": key, **simulation_kpis(group, assumptions)}
        for key, group in sim.groupby(by, observed=True)
    ]
    return pd.DataFrame(rows).set_index("group")
