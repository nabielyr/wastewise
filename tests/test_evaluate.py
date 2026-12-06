"""Unit tests for evaluation metrics, checked against hand-computed values.

Worked example: actual = [100, 200, 50], forecast = [110, 180, 50]
errors (forecast - actual) = [10, -20, 0]
MAE   = (10 + 20 + 0) / 3                       = 10
RMSE  = sqrt((100 + 400 + 0) / 3) = sqrt(166.67) = 12.9099
WAPE  = 30 / 350                                 = 0.085714
bias  = -10 / 3                                  = -3.3333
bias% = -10 / 350                                = -0.028571
RMSLE = sqrt((ln(111/101)^2 + ln(181/201)^2 + 0) / 3)
      = sqrt((0.094410^2 + 0.104808^2) / 3)      = 0.081441
"""

import math

import numpy as np
import pandas as pd
import pytest

from wastewise.models.evaluate import (
    bias,
    bias_pct,
    evaluate,
    evaluate_by,
    mae,
    rmse,
    rmsle,
    wape,
)

ACTUAL = [100, 200, 50]
FORECAST = [110, 180, 50]


def test_mae():
    assert mae(ACTUAL, FORECAST) == pytest.approx(10.0)


def test_rmse():
    assert rmse(ACTUAL, FORECAST) == pytest.approx(math.sqrt(500 / 3))
    assert rmse(ACTUAL, FORECAST) == pytest.approx(12.9099, abs=1e-4)


def test_rmsle():
    expected = math.sqrt((math.log(111 / 101) ** 2 + math.log(181 / 201) ** 2) / 3)
    assert rmsle(ACTUAL, FORECAST) == pytest.approx(expected)
    assert rmsle(ACTUAL, FORECAST) == pytest.approx(0.08144, abs=1e-5)


def test_wape():
    assert wape(ACTUAL, FORECAST) == pytest.approx(30 / 350)


def test_bias_sign_convention():
    assert bias(ACTUAL, FORECAST) == pytest.approx(-10 / 3)
    assert bias_pct(ACTUAL, FORECAST) == pytest.approx(-10 / 350)
    assert bias([10, 10], [15, 15]) == pytest.approx(5.0)  # over-forecast is positive


def test_perfect_forecast_scores_zero():
    scores = evaluate(ACTUAL, ACTUAL)
    assert all(value == pytest.approx(0.0) for value in scores.values())


def test_rmsle_clips_negative_forecasts():
    assert rmsle([0, 10], [-5, 10]) == pytest.approx(0.0)


def test_accepts_series_and_arrays():
    assert mae(pd.Series(ACTUAL), np.array(FORECAST)) == pytest.approx(10.0)


@pytest.mark.parametrize(
    ("actual", "forecast", "message"),
    [
        ([1, 2], [1], "shape mismatch"),
        ([], [], "empty"),
        ([1, np.nan], [1, 2], "NaN"),
    ],
)
def test_invalid_inputs_raise(actual, forecast, message):
    with pytest.raises(ValueError, match=message):
        mae(actual, forecast)


def test_wape_undefined_for_zero_demand():
    with pytest.raises(ValueError, match="undefined"):
        wape([0, 0], [1, 1])


def test_evaluate_returns_all_metrics():
    assert set(evaluate(ACTUAL, FORECAST)) == {"MAE", "RMSE", "RMSLE", "WAPE", "bias", "bias_pct"}


def test_evaluate_by_segment():
    df = pd.DataFrame(
        {
            "category": ["A", "A", "B"],
            "num_orders": ACTUAL,
            "forecast": FORECAST,
        }
    )
    table = evaluate_by(df, "category")
    assert table.loc["A", "MAE"] == pytest.approx(15.0)
    assert table.loc["B", "MAE"] == pytest.approx(0.0)
    assert table.loc["A", "rows"] == 2
    assert table.loc["A", "actual_total"] == pytest.approx(300.0)
