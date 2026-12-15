"""Tests for policy comparison."""

import pandas as pd
import pytest

from wastewise.simulation.policies import compare_policies


@pytest.fixture
def predictions():
    return pd.DataFrame(
        {
            "num_orders": [100, 100],
            "checkout_price": [10.0, 10.0],
            "fc_a": [150.0, 150.0],  # over-forecasts: waste 100, no stockout
            "fc_b": [110.0, 100.0],  # waste 10
        }
    )


def test_compare_policies_relative_change(predictions):
    table = compare_policies(predictions, {"a": "fc_a", "b": "fc_b"}, reference="a")
    assert table.loc["a", "waste"] == 100
    assert table.loc["b", "waste"] == 10
    assert table.loc["b", "waste_change_%"] == pytest.approx(-90.0)
    assert table.loc["a", "waste_change_%"] == pytest.approx(0.0)


def test_per_policy_buffers(predictions):
    table = compare_policies(
        predictions, {"a": "fc_a", "b": "fc_b"}, buffers={"b": 0.5}, reference="a"
    )
    assert table.loc["b", "buffer"] == 0.5
    assert table.loc["b", "stock"] == 165 + 150


def test_tradeoff_curve_is_monotonic_in_buffer(predictions):
    from wastewise.simulation.policies import tradeoff_curve

    curve = tradeoff_curve(predictions, {"b": "fc_b"}, buffers=(-0.2, 0.0, 0.2, 0.4))
    assert len(curve) == 4
    assert curve["waste"].is_monotonic_increasing
    assert curve["stockout"].is_monotonic_decreasing
