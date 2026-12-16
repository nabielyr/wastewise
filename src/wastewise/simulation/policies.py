"""Compare stocking policies (one per forecast) on the same weeks.

A policy is "prepare forecast x (1 + buffer)". Policies differ only in which forecast they use and
which buffer, so differences in waste and stockouts come from forecast quality alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wastewise.simulation.costs import DEFAULT_ASSUMPTIONS, CostAssumptions
from wastewise.simulation.inventory import simulate_policy
from wastewise.simulation.kpis import simulation_kpis

# Forecast column used by each named policy in the holdout prediction table
POLICIES = {
    "naive": "fc_naive",
    "moving average (4w)": "fc_ma4",
    "ridge": "fc_ridge",
    "lightgbm": "fc_lgbm",
}


def compare_policies(
    predictions: pd.DataFrame,
    policies: dict[str, str] | None = None,
    buffers: dict[str, float] | float = 0.0,
    assumptions: CostAssumptions = DEFAULT_ASSUMPTIONS,
    reference: str = "naive",
) -> pd.DataFrame:
    """KPIs per policy, plus waste and waste cost change vs ``reference`` (%).

    ``buffers`` is either one buffer for every policy or a dict per policy name.
    """
    policies = policies or POLICIES
    rows = []
    for name, col in policies.items():
        buffer = buffers.get(name, 0.0) if isinstance(buffers, dict) else buffers
        sim = simulate_policy(predictions, col, buffer)
        rows.append({"policy": name, "buffer": buffer, **simulation_kpis(sim, assumptions)})
    table = pd.DataFrame(rows).set_index("policy")
    if reference in table.index:
        ref = table.loc[reference]
        table["waste_change_%"] = 100 * (table["waste"] / ref["waste"] - 1)
        table["stockout_change_%"] = 100 * (table["stockout"] / ref["stockout"] - 1)
        if "waste_cost" in table:
            table["waste_cost_change_%"] = 100 * (table["waste_cost"] / ref["waste_cost"] - 1)
    return table


DEFAULT_BUFFERS = tuple(round(b, 2) + 0.0 for b in np.arange(-0.3, 1.01, 0.05))


def tradeoff_curve(
    predictions: pd.DataFrame,
    policies: dict[str, str] | None = None,
    buffers: tuple[float, ...] = DEFAULT_BUFFERS,
    assumptions: CostAssumptions | None = None,
) -> pd.DataFrame:
    """KPIs for every (policy, buffer) pair, long format, for waste-vs-stockout curves.

    For a fixed forecast, a larger buffer always means more waste and fewer stockouts; a better
    forecast shifts the whole curve towards the origin (less of both).
    """
    policies = policies or POLICIES
    rows = []
    for name, col in policies.items():
        for buffer in buffers:
            sim = simulate_policy(predictions, col, buffer)
            rows.append({"policy": name, "buffer": buffer, **simulation_kpis(sim, assumptions)})
    return pd.DataFrame(rows)
