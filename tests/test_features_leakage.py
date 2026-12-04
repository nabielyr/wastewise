"""Leakage tests: features for week t must not depend on orders of week t or later."""

import numpy as np
import pandas as pd
import pytest

from wastewise.features.build import (
    add_aggregate_features,
    add_lag_features,
    add_price_features,
    add_rolling_features,
    add_time_features,
)

LAG_COLS = ["orders_lag1", "orders_lag2", "orders_lag4"]
ROLL_COLS = ["orders_roll4_mean", "orders_roll4_std", "orders_roll12_max", "orders_roll12_min"]
AGG_COLS = ["meal_mean_lag1", "meal_mean_roll4", "center_mean_lag1", "category_mean_lag1"]


def make_panel(n_weeks=20, seed=0):
    """Two centers x two meals, every week present, random orders."""
    rng = np.random.default_rng(seed)
    rows = []
    for center in (10, 20):
        for meal, category in ((1885, "Beverages"), (2290, "Rice Bowl")):
            for week in range(1, n_weeks + 1):
                rows.append(
                    {
                        "week": week,
                        "center_id": center,
                        "meal_id": meal,
                        "category": category,
                        "checkout_price": 100.0 + week,
                        "base_price": 110.0,
                        "emailer_for_promotion": int(week % 5 == 0),
                        "homepage_featured": 0,
                        "num_orders": int(rng.integers(20, 500)),
                    }
                )
    df = pd.DataFrame(rows)
    df["category"] = df["category"].astype("category")
    return df


def build_all(df):
    out = add_lag_features(df)
    out = add_rolling_features(out)
    out = add_aggregate_features(out)
    return out


def row(df, week, center=10, meal=1885):
    mask = (df["week"] == week) & (df["center_id"] == center) & (df["meal_id"] == meal)
    return df.loc[mask].iloc[0]


@pytest.mark.parametrize("week", [5, 13, 20])
def test_features_at_week_t_ignore_orders_at_week_t(week):
    base = make_panel()
    changed = base.copy()
    mask = (changed["week"] == week) & (changed["center_id"] == 10) & (changed["meal_id"] == 1885)
    changed.loc[mask, "num_orders"] = 99_999

    before, after = build_all(base), build_all(changed)
    cols = LAG_COLS + ROLL_COLS + AGG_COLS
    pd.testing.assert_series_equal(row(before, week)[cols], row(after, week)[cols])


def test_features_at_week_t_plus_1_do_see_week_t():
    base = make_panel()
    changed = base.copy()
    mask = (changed["week"] == 8) & (changed["center_id"] == 10) & (changed["meal_id"] == 1885)
    changed.loc[mask, "num_orders"] = 99_999

    after = build_all(changed)
    nxt = row(after, 9)
    assert nxt["orders_lag1"] == 99_999
    assert nxt["orders_roll4_max"] == 99_999
    assert nxt["meal_mean_lag1"] > row(build_all(base), 9)["meal_mean_lag1"]


def test_future_rows_do_not_change_past_features():
    full = build_all(make_panel(n_weeks=20))
    truncated = build_all(make_panel(n_weeks=20).query("week <= 12"))
    cols = LAG_COLS + ROLL_COLS + AGG_COLS
    for week in (6, 12):
        pd.testing.assert_series_equal(row(full, week)[cols], row(truncated, week)[cols])

    time_full = add_time_features(make_panel(n_weeks=20))
    time_trunc = add_time_features(make_panel(n_weeks=20).query("week <= 12"))
    time_cols = ["series_age", "series_obs_count", "week_of_cycle", "trend"]
    pd.testing.assert_series_equal(row(time_full, 12)[time_cols], row(time_trunc, 12)[time_cols])


def test_lag_after_gap_is_nan_not_older_week():
    df = make_panel().query("not (center_id == 10 and meal_id == 1885 and week in [6, 7])")
    out = add_lag_features(df)
    r8 = row(out, 8)
    assert np.isnan(r8["orders_lag1"]) and np.isnan(r8["orders_lag2"])
    assert r8["orders_lag3"] == row(df, 5)["num_orders"]
    assert r8["weeks_since_last_obs"] == 3


def test_rolling_window_counts_weeks_not_rows():
    df = make_panel().query("not (center_id == 10 and meal_id == 1885 and week in [6, 7, 8, 9])")
    out = add_rolling_features(df)
    r10 = row(out, 10)
    # window 4 at week 10 covers weeks 6-9, which are all missing
    assert np.isnan(r10["orders_roll4_mean"])
    # window 12 at week 10 covers weeks 1-9, of which 1-5 exist
    expected = df[(df.center_id == 10) & (df.meal_id == 1885) & (df.week <= 5)]["num_orders"]
    assert r10["orders_roll12_mean"] == pytest.approx(expected.mean())


def test_first_week_has_no_history():
    out = build_all(make_panel())
    first = row(out, 1)
    assert first[LAG_COLS + ["orders_roll4_mean", "meal_mean_lag1"]].isna().all()


def test_price_change_uses_previous_week_price_only():
    df = make_panel()
    out = add_price_features(df)
    r = row(out, 6)
    assert r["price_change_pct"] == pytest.approx((100 + 6) / (100 + 5) - 1)
    assert np.isnan(row(out, 1)["price_change_pct"])
