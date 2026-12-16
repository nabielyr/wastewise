"""Choose stocking buffers that reach a target service level, and compare policies fairly.

Comparing policies at buffer 0 mixes two things: forecast accuracy and forecast bias (an
under-forecasting model wastes little but stocks out a lot). The fair question is: at the same
service level, how much does each forecast waste? The buffer is chosen on validation weeks and
then applied unchanged to the holdout, so the holdout result is an honest out-of-sample estimate.
"""

from __future__ import annotations

import pandas as pd

from wastewise.simulation.costs import DEFAULT_ASSUMPTIONS, CostAssumptions
from wastewise.simulation.inventory import simulate_policy
from wastewise.simulation.kpis import simulation_kpis
from wastewise.simulation.policies import POLICIES

TARGET_FILL_RATE = 0.95


def buffer_for_target(
    df: pd.DataFrame,
    forecast_col: str,
    target: float = TARGET_FILL_RATE,
    metric: str = "fill_rate",
    lo: float = -0.5,
    hi: float = 3.0,
    tol: float = 0.001,
) -> float:
    """Smallest buffer (to within ``tol``) whose ``metric`` reaches ``target``, by bisection.

    Fill rate and cycle service level never decrease as the buffer grows, so bisection is valid.
    Raises ValueError if even ``hi`` does not reach the target.
    """

    def score(buffer: float) -> float:
        return simulation_kpis(simulate_policy(df, forecast_col, buffer), None)[metric]

    if score(hi) < target:
        raise ValueError(f"{forecast_col}: {metric} {target} not reachable with buffer <= {hi}")
    if score(lo) >= target:
        return lo
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if score(mid) >= target:
            hi = mid
        else:
            lo = mid
    return round(hi, 4)


def equal_service_comparison(
    validation: pd.DataFrame,
    holdout: pd.DataFrame,
    policies: dict[str, str] | None = None,
    target: float = TARGET_FILL_RATE,
    metric: str = "fill_rate",
    assumptions: CostAssumptions = DEFAULT_ASSUMPTIONS,
    reference: str = "naive",
) -> pd.DataFrame:
    """Tune each policy's buffer on ``validation`` to hit ``target``, then simulate ``holdout``.

    Returns holdout KPIs per policy with the chosen buffer, and changes vs ``reference`` (%).
    """
    policies = policies or POLICIES
    rows = []
    for name, col in policies.items():
        buffer = buffer_for_target(validation, col, target, metric)
        kpis = simulation_kpis(simulate_policy(holdout, col, buffer), assumptions)
        rows.append({"policy": name, "buffer": buffer, **kpis})
    table = pd.DataFrame(rows).set_index("policy")
    ref = table.loc[reference]
    for col in ("waste", "waste_cost", "waste_kg", "stockout"):
        if col in table:
            table[f"{col}_change_%"] = 100 * (table[col] / ref[col] - 1)
    return table
