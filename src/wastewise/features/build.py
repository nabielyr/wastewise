"""Feature engineering for 1-week-ahead demand forecasting.

Leakage rule (docs/decisions.md D-007): a feature for week t may use orders up to week t-1 only.
Price and promotion columns of week t are allowed because they are set before the week starts.
Anything that looks back in time is computed by week number, so gaps in a series become NaN
instead of silently reaching further back.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wastewise.config import SERIES_KEYS, TIME_COL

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
