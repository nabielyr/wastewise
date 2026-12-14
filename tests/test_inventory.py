"""Tests for the stocking simulation, with hand-computed cases.

Case: actual = [100, 50, 80], forecast = [90, 60, 80]
buffer 0    -> stock [90, 60, 80], waste [0, 10, 0], stockout [10, 0, 0]
buffer 0.1  -> stock ceil([99, 66, 88]) = [99, 66, 88], waste [0, 16, 8], stockout [1, 0, 0]
buffer -0.5 -> stock [45, 30, 40], waste 0, stockout [55, 20, 40]
"""

import numpy as np
import pandas as pd
import pytest

from wastewise.simulation.inventory import simulate_policy, stock_quantity


@pytest.fixture
def df():
    return pd.DataFrame({"num_orders": [100, 50, 80], "fc": [90.0, 60.0, 80.0]})


def test_buffer_zero(df):
    out = simulate_policy(df, "fc")
    assert out["stock"].tolist() == [90, 60, 80]
    assert out["waste"].tolist() == [0, 10, 0]
    assert out["stockout"].tolist() == [10, 0, 0]
    assert out["served"].tolist() == [90, 50, 80]


def test_positive_buffer_rounds_up(df):
    out = simulate_policy(df, "fc", buffer=0.1)
    assert out["stock"].tolist() == [99, 66, 88]
    assert out["waste"].tolist() == [0, 16, 8]
    assert out["stockout"].tolist() == [1, 0, 0]


def test_negative_buffer(df):
    out = simulate_policy(df, "fc", buffer=-0.5)
    assert out["stock"].tolist() == [45, 30, 40]
    assert out["waste"].sum() == 0
    assert out["stockout"].tolist() == [55, 20, 40]


def test_accounting_identities_hold():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"num_orders": rng.integers(13, 500, 200), "fc": rng.uniform(0, 600, 200)})
    for buffer in (-0.3, 0.0, 0.25):
        out = simulate_policy(df, "fc", buffer)
        np.testing.assert_allclose(out["served"] + out["waste"], out["stock"])
        np.testing.assert_allclose(out["served"] + out["stockout"], out["num_orders"])
        assert ((out["waste"] == 0) | (out["stockout"] == 0)).all()


def test_stock_quantity_rounding_and_clipping():
    assert stock_quantity([10.0, 10.2, -5.0, 0.0]).tolist() == [10, 11, 0, 0]
    # exact products must not be bumped up by floating point noise
    assert stock_quantity([100.0], buffer=0.1).tolist() == [110]


@pytest.mark.parametrize("bad", [-1.0, -2.0])
def test_invalid_buffer_raises(bad):
    with pytest.raises(ValueError, match="buffer"):
        stock_quantity([10.0], buffer=bad)


def test_nan_forecast_raises():
    with pytest.raises(ValueError, match="NaN"):
        stock_quantity([np.nan])


def test_input_is_not_modified(df):
    before = df.copy()
    simulate_policy(df, "fc", 0.2)
    pd.testing.assert_frame_equal(df, before)
