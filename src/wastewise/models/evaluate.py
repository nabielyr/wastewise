"""Forecast evaluation metrics.

All metrics take actual and forecast demand on the original scale (orders, not log orders).
Sign convention for bias: forecast - actual, so positive bias means over-forecasting, which in
the waste simulation turns into over-preparation (waste).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ArrayLike = np.ndarray | pd.Series | list


def _to_arrays(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    actual = np.asarray(y_true, dtype="float64")
    forecast = np.asarray(y_pred, dtype="float64")
    if actual.shape != forecast.shape:
        raise ValueError(f"shape mismatch: actual {actual.shape} vs forecast {forecast.shape}")
    if actual.size == 0:
        raise ValueError("cannot evaluate an empty forecast")
    if np.isnan(actual).any() or np.isnan(forecast).any():
        raise ValueError("actual and forecast must not contain NaN")
    return actual, forecast


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean absolute error, in orders."""
    actual, forecast = _to_arrays(y_true, y_pred)
    return float(np.mean(np.abs(forecast - actual)))


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Root mean squared error, in orders. Sensitive to large misses on big series."""
    actual, forecast = _to_arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((forecast - actual) ** 2)))


def rmsle(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Root mean squared log error (the original competition metric).

    Forecasts below 0 are clipped to 0 first, since demand cannot be negative.
    """
    actual, forecast = _to_arrays(y_true, y_pred)
    if (actual < 0).any():
        raise ValueError("actual demand must be >= 0 for RMSLE")
    forecast = np.clip(forecast, 0, None)
    return float(np.sqrt(np.mean((np.log1p(forecast) - np.log1p(actual)) ** 2)))


def wape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Weighted absolute percentage error: sum(|forecast - actual|) / sum(actual).

    Scale-free and robust to small series, unlike MAPE. Returned as a fraction (0.25 = 25%).
    """
    actual, forecast = _to_arrays(y_true, y_pred)
    total = actual.sum()
    if total == 0:
        raise ValueError("WAPE is undefined when total actual demand is 0")
    return float(np.abs(forecast - actual).sum() / total)


def bias(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean of (forecast - actual), in orders. Positive = over-forecasting on average."""
    actual, forecast = _to_arrays(y_true, y_pred)
    return float(np.mean(forecast - actual))


def bias_pct(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Total forecast vs total actual as a fraction: sum(forecast - actual) / sum(actual)."""
    actual, forecast = _to_arrays(y_true, y_pred)
    return float((forecast - actual).sum() / actual.sum())


METRICS = {
    "MAE": mae,
    "RMSE": rmse,
    "RMSLE": rmsle,
    "WAPE": wape,
    "bias": bias,
    "bias_pct": bias_pct,
}


def evaluate(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """Return every metric in ``METRICS`` for one forecast."""
    return {name: fn(y_true, y_pred) for name, fn in METRICS.items()}


def evaluate_by(
    df: pd.DataFrame, by: str | list[str], actual: str = "num_orders", forecast: str = "forecast"
) -> pd.DataFrame:
    """Evaluate a forecast column per segment (e.g. by category), with row and volume counts."""
    rows = []
    for key, group in df.groupby(by, observed=True):
        scores = evaluate(group[actual], group[forecast])
        scores.update(rows=len(group), actual_total=float(group[actual].sum()))
        rows.append({"segment": key, **scores})
    return pd.DataFrame(rows).set_index("segment")
