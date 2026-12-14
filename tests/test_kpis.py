"""Tests for simulation KPIs, using the hand-computed case from test_inventory.py.

actual [100, 50, 80], forecast [90, 60, 80], buffer 0:
stock 230, served 220, waste 10, stockout 10, demand 230
waste_rate 10/230, stockout_rate 10/230, fill_rate 220/230, cycle service level 2/3
"""

import pandas as pd
import pytest

from wastewise.simulation.inventory import simulate_policy
from wastewise.simulation.kpis import kpis_by, simulation_kpis


@pytest.fixture
def sim():
    df = pd.DataFrame(
        {
            "num_orders": [100, 50, 80],
            "fc": [90.0, 60.0, 80.0],
            "checkout_price": [100.0, 200.0, 50.0],
            "category": ["A", "A", "B"],
        }
    )
    return simulate_policy(df, "fc")


def test_kpis_hand_computed(sim):
    k = simulation_kpis(sim)
    assert k["demand"] == 230 and k["stock"] == 230
    assert k["waste"] == 10 and k["stockout"] == 10
    assert k["waste_rate"] == pytest.approx(10 / 230)
    assert k["stockout_rate"] == pytest.approx(10 / 230)
    assert k["fill_rate"] == pytest.approx(220 / 230)
    assert k["cycle_service_level"] == pytest.approx(2 / 3)
    assert k["waste_cost"] == pytest.approx(10 * 200 * 0.35)
    assert k["waste_kg"] == pytest.approx(10 * 0.4)


def test_kpis_without_cost(sim):
    k = simulation_kpis(sim, assumptions=None)
    assert "waste_cost" not in k


def test_fill_rate_plus_stockout_rate_is_one(sim):
    k = simulation_kpis(sim)
    assert k["fill_rate"] + k["stockout_rate"] == pytest.approx(1.0)


def test_kpis_by_group(sim):
    table = kpis_by(sim, "category")
    assert table.loc["A", "waste"] == 10
    assert table.loc["B", "fill_rate"] == pytest.approx(1.0)
