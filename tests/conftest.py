"""Shared synthetic data for model tests (no real data needed)."""

import numpy as np
import pandas as pd
import pytest

CENTERS = {10: ("TYPE_A", 590, 56, 3.7), 20: ("TYPE_B", 679, 34, 6.7), 30: ("TYPE_C", 456, 56, 2.0)}
MEALS = {1885: ("Beverages", "Thai"), 2290: ("Rice Bowl", "Indian"), 1754: ("Sandwich", "Italian")}


def make_clean_panel(n_weeks: int = 40, seed: int = 0) -> pd.DataFrame:
    """A small clean-format dataset: 3 centers x 3 meals, demand driven by price and promotions."""
    rng = np.random.default_rng(seed)
    rows = []
    for center, (ctype, city, region, area) in CENTERS.items():
        for meal, (category, cuisine) in MEALS.items():
            level = rng.uniform(50, 400)
            for week in range(1, n_weeks + 1):
                base = 150.0 + 10 * (meal % 7)
                discount = rng.choice([0.0, 0.0, 0.1, 0.3])
                email = int(rng.random() < 0.15)
                home = int(rng.random() < 0.1)
                demand = level * (1 + 2 * discount) * (1 + 0.8 * email + 0.4 * home)
                rows.append(
                    {
                        "week": week,
                        "center_id": center,
                        "meal_id": meal,
                        "checkout_price": round(base * (1 - discount), 2),
                        "base_price": base,
                        "emailer_for_promotion": email,
                        "homepage_featured": home,
                        "num_orders": max(13, int(demand * rng.lognormal(0, 0.2))),
                        "city_code": city,
                        "region_code": region,
                        "center_type": ctype,
                        "op_area": area,
                        "category": category,
                        "cuisine": cuisine,
                        "price_anomaly": False,
                    }
                )
    df = pd.DataFrame(rows)
    for col in ("center_type", "category", "cuisine"):
        df[col] = df[col].astype("category")
    return df.sort_values(["center_id", "meal_id", "week"]).reset_index(drop=True)


@pytest.fixture
def clean_panel():
    return make_clean_panel()


@pytest.fixture
def feature_panel(clean_panel):
    from wastewise.features.build import build_features

    return build_features(clean_panel)
