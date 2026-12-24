"""Feature engineering for 1-week-ahead demand forecasting.

Leakage rule (docs/decisions.md D-007): a feature for week t may use orders up to week t-1 only.
Price and promotion columns of week t are allowed because they are set before the week starts.
Anything that looks back in time is computed by week number, so gaps in a series become NaN
instead of silently reaching further back.

Running this module builds data/processed/features.parquet from the clean dataset:
    python -m wastewise.features.build
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from wastewise.config import FEATURES_FILE, PROCESSED_DATA_DIR, SERIES_KEYS, TARGET_COL, TIME_COL
from wastewise.utils.log import setup_logging

logger = logging.getLogger(__name__)

KEYS = list(SERIES_KEYS)


def lag_by_week(df: pd.DataFrame, col: str, k: int, keys: list[str] = KEYS) -> pd.Series:
    """Return ``col`` from week t-k of the same group for every row (NaN if that week is absent)."""
    lookup = df.set_index([*keys, TIME_COL])[col]
    target = pd.MultiIndex.from_arrays([df[key] for key in keys] + [df[TIME_COL] - k])
    return pd.Series(lookup.reindex(target).to_numpy(), index=df.index, name=f"{col}_lag{k}")


def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add discount, relative price and promotion features (all known before week t starts).

    - ``discount``: base_price - checkout_price (negative when sold above base price)
    - ``discount_pct``: discount as a share of base_price
    - ``price_vs_meal_week``: checkout_price / median checkout_price of the same meal across all
      centers in the same week (cross-sectional, so it uses no future weeks)
    - ``price_change_pct``: change vs the same series' checkout_price in week t-1 (NaN after a gap)
    - ``promo_any`` / ``promo_both``: at least one / both promotion flags set
    """
    out = df.copy()
    out["discount"] = out["base_price"] - out["checkout_price"]
    out["discount_pct"] = out["discount"] / out["base_price"]

    meal_week_median = out.groupby(["meal_id", TIME_COL], observed=True)[
        "checkout_price"
    ].transform("median")
    out["price_vs_meal_week"] = out["checkout_price"] / meal_week_median

    prev_price = lag_by_week(out, "checkout_price", 1)
    out["price_change_pct"] = out["checkout_price"] / prev_price - 1

    email = out["emailer_for_promotion"].astype(bool)
    home = out["homepage_featured"].astype(bool)
    out["promo_any"] = (email | home).astype(np.int8)
    out["promo_both"] = (email & home).astype(np.int8)
    return out


DEMAND_LAGS = (1, 2, 3, 4, 8, 12, 52)


def add_lag_features(df: pd.DataFrame, lags: tuple[int, ...] = DEMAND_LAGS) -> pd.DataFrame:
    """Add ``orders_lag{k}``: orders of the same series in week t-k, looked up by week number.

    Lag 52 (same week last year) is included because EDA found weak yearly seasonality.
    A lag is NaN when that week is missing from the series; no zero-filling.
    Also adds ``weeks_since_last_obs``: weeks between t and the series' previous observed week.
    """
    out = df.copy()
    for k in lags:
        out[f"orders_lag{k}"] = lag_by_week(out, TARGET_COL, k).astype("float32")

    prev_week = out.sort_values([*KEYS, TIME_COL]).groupby(KEYS, observed=True)[TIME_COL].shift(1)
    out["weeks_since_last_obs"] = (out[TIME_COL] - prev_week.reindex(out.index)).astype("float32")
    return out


ROLLING_WINDOWS = (4, 12)
ROLLING_STATS = ("mean", "std", "min", "max")


def to_wide(df: pd.DataFrame, col: str, keys: list[str] = KEYS) -> pd.DataFrame:
    """Pivot ``col`` to one row per week (all weeks in range, gaps as NaN), one column per group."""
    wide = df.pivot(index=TIME_COL, columns=keys, values=col)
    weeks = range(int(wide.index.min()), int(wide.index.max()) + 1)
    return wide.reindex(weeks)


def lookup_wide(wide: pd.DataFrame, df: pd.DataFrame, keys: list[str] = KEYS) -> np.ndarray:
    """Return the value of ``wide`` at (week, group) for every row of ``df``."""
    rows = wide.index.get_indexer(pd.Index(df[TIME_COL]))
    if len(keys) == 1:
        cols = wide.columns.get_indexer(pd.Index(df[keys[0]]))
    else:
        cols = wide.columns.get_indexer(pd.MultiIndex.from_arrays([df[key] for key in keys]))
    values = wide.to_numpy(dtype="float64")
    result = np.full(len(df), np.nan)
    found = (rows >= 0) & (cols >= 0)
    result[found] = values[rows[found], cols[found]]
    return result


def add_rolling_features(
    df: pd.DataFrame,
    windows: tuple[int, ...] = ROLLING_WINDOWS,
    stats: tuple[str, ...] = ROLLING_STATS,
) -> pd.DataFrame:
    """Add ``orders_roll{w}_{stat}`` over weeks t-w .. t-1 of the same series.

    The series is shifted by one week before rolling, so week t never sees its own orders.
    Windows are measured in weeks, not rows: missing weeks count as NaN inside the window and are
    skipped by the statistic. std needs at least 2 observations, the others at least 1.
    """
    out = df.copy()
    shifted = to_wide(out, TARGET_COL).astype("float64").shift(1)
    for w in windows:
        roller = shifted.rolling(w, min_periods=1)
        for stat in stats:
            if stat == "std":
                values = shifted.rolling(w, min_periods=2).std()
            else:
                values = getattr(roller, stat)()
            out[f"orders_roll{w}_{stat}"] = lookup_wide(values, out).astype("float32")
    return out


AGGREGATE_LEVELS = {"meal": ["meal_id"], "center": ["center_id"], "category": ["category"]}


def add_aggregate_features(df: pd.DataFrame, roll_window: int = 4) -> pd.DataFrame:
    """Add lagged demand of the series' meal, center and category across the whole network.

    For each level the mean orders per active row is computed per week, then shifted by one week:
    ``{level}_mean_lag1`` is week t-1 and ``{level}_mean_roll{w}`` the mean over weeks t-w .. t-1.
    These tell the model how the meal (all centers), the center (all meals) and the category are
    trending, which helps short or gappy series. Week t's own orders are never used.
    """
    out = df.copy()
    for level, keys in AGGREGATE_LEVELS.items():
        weekly = out.groupby([TIME_COL, *keys], observed=True)[TARGET_COL].mean().reset_index()
        shifted = to_wide(weekly, TARGET_COL, keys).shift(1)
        rolled = shifted.rolling(roll_window, min_periods=1).mean()
        out[f"{level}_mean_lag1"] = lookup_wide(shifted, out, keys).astype("float32")
        out[f"{level}_mean_roll{roll_window}"] = lookup_wide(rolled, out, keys).astype("float32")
    return out


# Identifier-like integers that must be treated as labels, not quantities
CODE_COLS = ("center_id", "meal_id", "city_code", "region_code")
# Already categorical in the clean data
LABEL_COLS = ("center_type", "category", "cuisine")


def add_categorical_features(
    df: pd.DataFrame, categories: dict[str, list] | None = None
) -> pd.DataFrame:
    """Add ``{col}_cat`` category columns for ID/code columns and fix category order for labels.

    Category levels are sorted so the integer codes are stable across runs. Pass ``categories``
    (from ``category_levels``) to reuse the training levels on new data; unseen values become NaN.
    The original integer ID columns are kept because they are the series keys.
    """
    out = df.copy()
    categories = categories or category_levels(out)
    for col in CODE_COLS:
        out[f"{col}_cat"] = pd.Categorical(out[col], categories=categories[col])
    for col in LABEL_COLS:
        out[col] = pd.Categorical(out[col].astype("object"), categories=categories[col])
    return out


def category_levels(df: pd.DataFrame) -> dict[str, list]:
    """Return the sorted levels of every categorical feature in ``df``."""
    return {col: sorted(df[col].dropna().unique().tolist()) for col in (*CODE_COLS, *LABEL_COLS)}


def categorical_feature_names() -> list[str]:
    """Names of the categorical model features produced by ``add_categorical_features``."""
    return [f"{col}_cat" for col in CODE_COLS] + list(LABEL_COLS)


WEEKS_PER_YEAR = 52


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar-free time features (the data has a week index only, no dates).

    - ``week_of_cycle``: position in an assumed 52-week year (1..52), plus ``week_sin``/``week_cos``
      so week 52 and week 1 are close
    - ``trend``: the raw week index, for slow drift
    - ``series_age``: weeks since the series' first observation (uses only weeks <= t)
    - ``series_obs_count``: number of earlier weeks with orders in the series
    """
    out = df.copy()
    week = out[TIME_COL].astype("int32")
    out["week_of_cycle"] = ((week - 1) % WEEKS_PER_YEAR + 1).astype(np.int8)
    angle = 2 * np.pi * (out["week_of_cycle"] - 1) / WEEKS_PER_YEAR
    out["week_sin"] = np.sin(angle).astype("float32")
    out["week_cos"] = np.cos(angle).astype("float32")
    out["trend"] = week

    ordered = out.sort_values([*KEYS, TIME_COL])
    grouped = ordered.groupby(KEYS, observed=True)[TIME_COL]
    out["series_age"] = (ordered[TIME_COL] - grouped.transform("min")).reindex(out.index)
    out["series_obs_count"] = grouped.cumcount().reindex(out.index).astype("int32")
    return out


BASE_NUMERIC = [
    "checkout_price",
    "base_price",
    "emailer_for_promotion",
    "homepage_featured",
    "op_area",
    "price_anomaly",
]


def build_features(df: pd.DataFrame, categories: dict[str, list] | None = None) -> pd.DataFrame:
    """Run every feature step on the clean dataset and return it sorted by series and week."""
    out = df.sort_values([*KEYS, TIME_COL]).reset_index(drop=True)
    out = add_price_features(out)
    out = add_lag_features(out)
    out = add_rolling_features(out)
    out = add_aggregate_features(out)
    out = add_categorical_features(out, categories)
    out = add_time_features(out)
    out["price_anomaly"] = out["price_anomaly"].astype(np.int8)
    return out


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Model input columns: base numerics plus every engineered feature, in a stable order."""
    engineered_prefixes = (
        "discount",
        "price_",
        "promo_",
        "orders_",
        "weeks_since",
        "meal_mean",
        "center_mean",
        "category_mean",
        "week_",
        "trend",
        "series_",
    )
    engineered = [c for c in df.columns if c.startswith(engineered_prefixes) and c != TARGET_COL]
    return (
        BASE_NUMERIC
        + [c for c in engineered if c not in BASE_NUMERIC]
        + (categorical_feature_names())
    )


def build_features_dataset(processed_dir: Path = PROCESSED_DATA_DIR) -> Path:
    """Build features from data/processed/clean.parquet and write features.parquet next to it."""
    from wastewise.data.clean import load_clean

    features = build_features(load_clean(processed_dir))
    out_path = Path(processed_dir) / FEATURES_FILE
    features.to_parquet(out_path, index=False)
    n_features = len(feature_columns(features))
    logger.info("Wrote %s rows with %d features to %s", f"{len(features):,}", n_features, out_path)
    return out_path


def load_features(processed_dir: Path = PROCESSED_DATA_DIR) -> pd.DataFrame:
    """Read the feature table written by ``build_features_dataset``.

    Parquet does not keep the category dtype of integer-valued ``*_cat`` columns, so the
    categorical encodings are rebuilt from the ID columns (deterministic, sorted levels).
    """
    path = Path(processed_dir) / FEATURES_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run `make features` first.")
    return add_categorical_features(pd.read_parquet(path))


if __name__ == "__main__":
    setup_logging()
    build_features_dataset()
