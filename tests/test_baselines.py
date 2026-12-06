"""Tests for baseline forecasts on a small hand-built series."""

import numpy as np
import pandas as pd
import pytest

from wastewise.features.build import (
    add_aggregate_features,
    add_lag_features,
    add_rolling_features,
)
from wastewise.models.baselines import forecast_sources, last_observed, naive_last_week


def make_features(weeks, orders, meal_orders=None):
    """One series (center 10, meal 1) plus optionally a second center for meal-level means."""
    rows = [
        {"week": w, "center_id": 10, "meal_id": 1, "category": "A", "num_orders": o}
        for w, o in zip(weeks, orders, strict=True)
    ]
    if meal_orders:
        rows += [
            {"week": w, "center_id": 20, "meal_id": 1, "category": "A", "num_orders": o}
            for w, o in meal_orders
        ]
    df = pd.DataFrame(rows).astype({"category": "category"})
    return add_aggregate_features(add_rolling_features(add_lag_features(df)))


def series(df, center=10):
    return df[df["center_id"] == center]


def test_naive_uses_previous_week():
    df = make_features([1, 2, 3], [100, 120, 90])
    assert naive_last_week(df).tolist()[1:] == [100.0, 120.0]


def test_naive_falls_back_to_last_observed_after_gap():
    df = make_features([1, 2, 5], [100, 120, 90])
    s = series(df)
    assert naive_last_week(df)[s.index[-1]] == 120.0
    assert forecast_sources(df["orders_lag1"], df)[s.index[-1]] == "last_observed"


def test_new_series_falls_back_to_meal_mean():
    df = make_features([3], [50], meal_orders=[(1, 200), (2, 300), (3, 310)])
    first_row = series(df).index[0]
    assert naive_last_week(df)[first_row] == pytest.approx(300.0)
    assert forecast_sources(df["orders_lag1"], df)[first_row] == "meal_mean_lag1"


def test_first_week_without_any_history_is_missing():
    df = make_features([1, 2], [100, 120])
    assert np.isnan(naive_last_week(df).iloc[0])
    assert forecast_sources(df["orders_lag1"], df).iloc[0] == "missing"


def test_last_observed_respects_original_row_order():
    df = make_features([1, 2, 3], [100, 120, 90]).iloc[::-1]
    values = last_observed(df)
    assert values.iloc[:2].tolist() == [120.0, 100.0]
    assert np.isnan(values.iloc[2])


def test_moving_average_uses_previous_four_weeks():
    from wastewise.models.baselines import moving_average

    df = make_features([1, 2, 3, 4, 5, 6], [100, 200, 300, 400, 500, 999])
    assert moving_average(df, 4).iloc[5] == pytest.approx((200 + 300 + 400 + 500) / 4)


def test_seasonal_naive_uses_week_minus_52_and_falls_back():
    from wastewise.models.baselines import seasonal_naive

    weeks = list(range(1, 55))
    df = make_features(weeks, [w * 10 for w in weeks])
    fc = seasonal_naive(df)
    assert fc.iloc[52] == 10.0  # week 53 -> week 1
    assert fc.iloc[10] == 100.0  # week 11 has no week -41 -> lag 1 (week 10)


def test_add_baseline_forecasts_adds_all_columns():
    from wastewise.models.baselines import BASELINES, add_baseline_forecasts

    df = make_features(list(range(1, 15)), [100] * 14)
    out = add_baseline_forecasts(df)
    assert all(f"fc_{name}" in out for name in BASELINES)
    assert out["fc_ma4"].iloc[-1] == pytest.approx(100.0)
