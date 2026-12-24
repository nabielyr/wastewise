"""Choose stocking buffers that reach a target service level, and compare policies fairly.

Comparing policies at buffer 0 mixes two things: forecast accuracy and forecast bias (an
under-forecasting model wastes little but stocks out a lot). The fair question is: at the same
service level, how much does each forecast waste? The buffer is chosen on validation weeks and
then applied unchanged to the holdout, so the holdout result is an honest out-of-sample estimate.
"""

from __future__ import annotations

import pandas as pd

from wastewise.config import TIME_COL, VALIDATION_WEEKS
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


def _add_changes(table: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Add % change vs the reference policy for waste, waste cost, waste weight and stockouts."""
    ref = table.loc[reference]
    for col in ("waste", "waste_cost", "waste_kg", "stockout"):
        if col in table:
            table[f"{col}_change_%"] = 100 * (table[col] / ref[col] - 1)
    return table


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
    return _add_changes(table, reference)


def rolling_buffer_comparison(
    past: pd.DataFrame,
    holdout: pd.DataFrame,
    policies: dict[str, str] | None = None,
    target: float = TARGET_FILL_RATE,
    window: int = VALIDATION_WEEKS,
    assumptions: CostAssumptions = DEFAULT_ASSUMPTIONS,
    reference: str = "naive",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-tune each policy's buffer every week on the previous ``window`` weeks, as in operation.

    For holdout week t the buffer only uses forecasts and orders of weeks t-window .. t-1 (from
    ``past`` and the already elapsed holdout weeks), so the result is fully out-of-sample.
    Returns (holdout KPIs per policy, chosen buffer per week and policy).
    """
    policies = policies or POLICIES
    timeline = pd.concat([past, holdout], ignore_index=True)
    rows, buffers = [], []
    for name, col in policies.items():
        weekly = []
        for week in sorted(holdout[TIME_COL].unique()):
            current = holdout[holdout[TIME_COL] == week]
            recent = timeline[timeline[TIME_COL].between(week - window, week - 1)]
            buffer = buffer_for_target(recent, col, target, tol=0.005)
            weekly.append(simulate_policy(current, col, buffer))
            buffers.append({"policy": name, TIME_COL: week, "buffer": buffer})
        rows.append({"policy": name, **simulation_kpis(pd.concat(weekly), assumptions)})
    chosen = pd.DataFrame(buffers)
    table = pd.DataFrame(rows).set_index("policy")
    table.insert(0, "mean_buffer", chosen.groupby("policy")["buffer"].mean())
    return _add_changes(table, reference), chosen
