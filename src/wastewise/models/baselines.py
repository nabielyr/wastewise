"""Simple baseline forecasts that the ML model has to beat.

All baselines work on the feature table (``wastewise.features.build``) and use only information
up to week t-1. When the primary value is missing (gap or new series) they fall back, in order, to
the series' last observed orders, then the meal's mean orders in week t-1, then the meal's mean
over weeks t-4..t-1. ``forecast_sources`` shows which source served each row.

Always compute baselines on the full feature table and filter to a split afterwards: the
last-observed fallback needs the weeks before the split to be present.
"""

from __future__ import annotations

import pandas as pd

from wastewise.config import SERIES_KEYS, TARGET_COL, TIME_COL

FALLBACK_COLS = ("last_observed", "meal_mean_lag1", "meal_mean_roll4")


def last_observed(df: pd.DataFrame) -> pd.Series:
    """Orders of the series' previous observed week (any distance back), NaN for the first week."""
    ordered = df.sort_values([*SERIES_KEYS, TIME_COL])
    prev = ordered.groupby(list(SERIES_KEYS), observed=True)[TARGET_COL].shift(1)
    return prev.reindex(df.index).astype("float64")


def _with_fallback(primary: pd.Series, df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Fill gaps in ``primary`` from the fallback chain; also return which source was used."""
    forecast = primary.astype("float64").copy()
    source = pd.Series("primary", index=df.index).where(forecast.notna(), None)
    candidates = {"last_observed": last_observed(df)}
    candidates.update({col: df[col].astype("float64") for col in FALLBACK_COLS[1:]})
    for name, values in candidates.items():
        fill = forecast.isna() & values.notna()
        forecast[fill] = values[fill]
        source[fill] = name
    return forecast, source.fillna("missing")


def naive_last_week(df: pd.DataFrame) -> pd.Series:
    """Forecast(t) = orders(t-1) of the same series."""
    return _with_fallback(df["orders_lag1"], df)[0].rename("naive")


def forecast_sources(primary: pd.Series, df: pd.DataFrame) -> pd.Series:
    """Per-row source of the forecast: 'primary', a fallback column name, or 'missing'."""
    return _with_fallback(primary, df)[1]


def moving_average(df: pd.DataFrame, window: int = 4) -> pd.Series:
    """Forecast(t) = mean orders over weeks t-window .. t-1 (missing weeks skipped)."""
    return _with_fallback(df[f"orders_roll{window}_mean"], df)[0].rename(f"ma{window}")


def seasonal_naive(df: pd.DataFrame) -> pd.Series:
    """Forecast(t) = orders in week t-52 (same week last year), else the naive fallback chain.

    EDA found only weak yearly seasonality, so this is mainly a sanity check.
    """
    primary = df["orders_lag52"].fillna(df["orders_lag1"])
    return _with_fallback(primary, df)[0].rename("seasonal_naive")


BASELINES = {
    "naive": naive_last_week,
    "ma4": lambda df: moving_average(df, 4),
    "ma12": lambda df: moving_average(df, 12),
    "seasonal_naive": seasonal_naive,
}


def add_baseline_forecasts(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` with one forecast column per baseline (named ``fc_<baseline>``)."""
    out = df.copy()
    for name, fn in BASELINES.items():
        out[f"fc_{name}"] = fn(out)
    return out
