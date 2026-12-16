"""Tests for buffer optimisation."""

import numpy as np
import pandas as pd
import pytest

from wastewise.simulation.inventory import simulate_policy
from wastewise.simulation.kpis import simulation_kpis
from wastewise.simulation.optimize import buffer_for_target, equal_service_comparison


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
