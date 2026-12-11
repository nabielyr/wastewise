"""Tests for segmented error analysis."""

import pandas as pd
import pytest

from wastewise.models.analysis import compare_segments, segment_errors


@pytest.fixture
def predictions():
    return pd.DataFrame(
        {
            "category": ["A", "A", "B", "B"],
            "num_orders": [100, 100, 50, 50],
            "fc_naive": [120, 80, 40, 60],
            "fc_lgbm": [105, 95, 30, 70],
        }
    )


def test_segment_errors_long_format(predictions):
    table = segment_errors(predictions, "category", models=("naive", "lgbm"))
    assert len(table) == 4
    a_naive = table[(table.category == "A") & (table.model == "naive")].iloc[0]
    assert a_naive["WAPE"] == pytest.approx(40 / 200)
    assert a_naive["volume_share"] == pytest.approx(200 / 300)


def test_compare_segments_picks_best_and_improvement(predictions):
    wide = compare_segments(predictions, "category", models=("naive", "lgbm"))
    assert wide.loc["A", "best_model"] == "lgbm"
    assert wide.loc["B", "best_model"] == "naive"
    assert wide.loc["A", "lgbm_vs_naive_%"] == pytest.approx(100 * (1 - (10 / 200) / (40 / 200)))
    assert list(wide.index) == ["A", "B"]  # sorted by volume


def test_volume_segment_uses_history_only():
    from wastewise.models.analysis import add_volume_segment

    history = pd.DataFrame(
        {
            "center_id": [1, 2, 3, 4],
            "meal_id": [1, 1, 1, 1],
            "num_orders": [10, 20, 300, 400],
        }
    )
    preds = pd.DataFrame({"center_id": [1, 4, 5], "meal_id": [1, 1, 1], "num_orders": [999, 1, 50]})
    out = add_volume_segment(preds, history)
    assert out["volume"].tolist() == ["low", "high", "new"]
