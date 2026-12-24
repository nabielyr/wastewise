"""Weekly stocking policy simulation.

Each week a center prepares ``Q = ceil(forecast x (1 + buffer))`` portions of a meal for the coming
week, then demand arrives:

- served   = min(Q, actual)
- waste    = max(Q - actual, 0)    portions prepared but not sold (assumed discarded)
- stockout = max(actual - Q, 0)    orders that could not be served

Assumptions (see docs/methodology.md): prepared food does not carry over to the next week, unmet
demand is lost (not back-ordered), and the forecast is the only input to the decision. The dataset
has no waste column, so this simulation is how waste is estimated.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from wastewise.config import TARGET_COL


def stock_quantity(
    forecast: np.ndarray | pd.Series | Sequence[float], buffer: float = 0.0
) -> np.ndarray:
    """Portions to prepare: forecast scaled by (1 + buffer), rounded up, never below 0.

    A negative buffer prepares less than the forecast; buffer must be > -1.
    """
    if buffer <= -1:
        raise ValueError("buffer must be greater than -1")
    values = np.asarray(forecast, dtype="float64")
    if np.isnan(values).any():
        raise ValueError("forecast must not contain NaN")
    return np.ceil(np.clip(values, 0, None) * (1 + buffer) - 1e-9).clip(min=0)


def simulate_policy(
    df: pd.DataFrame,
    forecast_col: str,
    buffer: float = 0.0,
    actual_col: str = TARGET_COL,
) -> pd.DataFrame:
    """Simulate one stocking policy row by row; adds stock, served, waste and stockout columns."""
    actual = df[actual_col].to_numpy(dtype="float64")
    stock = stock_quantity(df[forecast_col], buffer)
    out = df.copy()
    out["stock"] = stock
    out["served"] = np.minimum(stock, actual)
    out["waste"] = np.maximum(stock - actual, 0)
    out["stockout"] = np.maximum(actual - stock, 0)
    return out
