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
