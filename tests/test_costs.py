"""Tests for waste cost and weight estimation."""

import pandas as pd
import pytest

from wastewise.simulation.costs import CostAssumptions, add_waste_costs


@pytest.fixture
def sim():
    return pd.DataFrame({"waste": [0, 10, 4], "checkout_price": [200.0, 100.0, 50.0]})


def test_default_costs(sim):
    out = add_waste_costs(sim)
    assert out["unit_cost"].tolist() == pytest.approx([70.0, 35.0, 17.5])
    assert out["waste_cost"].tolist() == pytest.approx([0.0, 350.0, 70.0])
    assert out["waste_kg"].tolist() == pytest.approx([0.0, 4.0, 1.6])


def test_custom_assumptions(sim):
    a = CostAssumptions(ingredient_cost_ratio=0.5, kg_per_portion=0.25, price_to_currency=100.0)
    out = add_waste_costs(sim, a)
    assert out["waste_cost"].sum() == pytest.approx((10 * 100 + 4 * 50) * 0.5 * 100)
    assert out["waste_kg"].sum() == pytest.approx(14 * 0.25)


@pytest.mark.parametrize(
    "kwargs",
    [{"ingredient_cost_ratio": 1.5}, {"kg_per_portion": -1}, {"price_to_currency": 0}],
)
def test_invalid_assumptions(kwargs):
    with pytest.raises(ValueError):
        CostAssumptions(**kwargs)
