"""Tests for buffer optimisation."""

import numpy as np
import pandas as pd
import pytest

from wastewise.simulation.inventory import simulate_policy
from wastewise.simulation.kpis import simulation_kpis
from wastewise.simulation.optimize import (
    buffer_for_target,
    equal_service_comparison,
    rolling_buffer_comparison,
)


@pytest.fixture
def data():
    rng = np.random.default_rng(1)
    actual = rng.integers(20, 400, 500)
    return pd.DataFrame(
        {
            "num_orders": actual,
            "checkout_price": 100.0,
            "fc_good": actual * rng.lognormal(0, 0.1, 500),
            "fc_bad": actual * rng.lognormal(-0.2, 0.4, 500),
        }
    )


def test_buffer_reaches_target_and_is_minimal(data):
    buffer = buffer_for_target(data, "fc_good", target=0.95)
    reached = simulation_kpis(simulate_policy(data, "fc_good", buffer), None)["fill_rate"]
    below = simulation_kpis(simulate_policy(data, "fc_good", buffer - 0.01), None)["fill_rate"]
    assert reached >= 0.95
    assert below < 0.95


def test_worse_forecast_needs_bigger_buffer(data):
    assert buffer_for_target(data, "fc_bad") > buffer_for_target(data, "fc_good")


def test_unreachable_target_raises(data):
    with pytest.raises(ValueError, match="not reachable"):
        buffer_for_target(data, "fc_bad", target=0.999999, hi=0.1)


def test_equal_service_better_forecast_wastes_less(data):
    policies = {"bad": "fc_bad", "good": "fc_good"}
    table = equal_service_comparison(data, data, policies, target=0.95, reference="bad")
    assert (table["fill_rate"] >= 0.95 - 1e-9).all()
    assert table.loc["good", "waste"] < table.loc["bad", "waste"]
    assert table.loc["good", "waste_change_%"] < 0


def test_rolling_buffers_use_past_weeks_only(data):
    timeline = data.assign(week=np.repeat(np.arange(1, 11), 50))
    past, holdout = timeline[timeline["week"] <= 6], timeline[timeline["week"] > 6]
    policies = {"naive": "fc_bad", "good": "fc_good"}
    table, buffers = rolling_buffer_comparison(past, holdout, policies, window=4)
    assert buffers.groupby("policy")["week"].apply(list).to_dict()["good"] == [7, 8, 9, 10]

    # changing the last week's demand must not change any chosen buffer
    changed = holdout.copy()
    changed.loc[changed["week"] == 10, "num_orders"] *= 5
    _, after = rolling_buffer_comparison(past, changed, policies, window=4)
    pd.testing.assert_frame_equal(buffers, after)
    assert table.loc["good", "waste_change_%"] < 0
