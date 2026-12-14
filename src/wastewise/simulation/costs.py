"""Convert simulated waste into estimated cost and weight.

The dataset has no cost or weight data, so these are configurable assumptions (docs/decisions.md
D-009). Money stays in the dataset's unknown "price units" unless ``price_to_currency`` is set.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd


@dataclass(frozen=True)
class CostAssumptions:
    """Assumptions used to value one wasted portion.

    - ``ingredient_cost_ratio``: food cost of a portion as a share of its checkout price
    - ``kg_per_portion``: weight of one prepared portion in kilograms
    - ``price_to_currency``: multiply price units by this to get a real currency (1.0 = keep units)
    """

    ingredient_cost_ratio: float = 0.35
    kg_per_portion: float = 0.4
    price_to_currency: float = 1.0

    def __post_init__(self) -> None:
        if not 0 <= self.ingredient_cost_ratio <= 1:
            raise ValueError("ingredient_cost_ratio must be between 0 and 1")
        if self.kg_per_portion < 0 or self.price_to_currency <= 0:
            raise ValueError("kg_per_portion must be >= 0 and price_to_currency > 0")

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


DEFAULT_ASSUMPTIONS = CostAssumptions()


def add_waste_costs(
    sim: pd.DataFrame,
    assumptions: CostAssumptions = DEFAULT_ASSUMPTIONS,
    price_col: str = "checkout_price",
) -> pd.DataFrame:
    """Add per-row ``unit_cost``, ``waste_cost`` and ``waste_kg`` to a simulation result.

    Unit cost = checkout price x ingredient cost ratio x price_to_currency.
    """
    out = sim.copy()
    out["unit_cost"] = (
        out[price_col] * assumptions.ingredient_cost_ratio * assumptions.price_to_currency
    )
    out["waste_cost"] = out["waste"] * out["unit_cost"]
    out["waste_kg"] = out["waste"] * assumptions.kg_per_portion
    return out
