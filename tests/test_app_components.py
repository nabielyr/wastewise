"""Tests for non-UI helpers of the dashboard components."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from components.charts import MODEL_COLORS, bar_chart, line_chart, style_figure  # noqa: E402
from components.ui import fmt_compact, fmt_int, fmt_pct  # noqa: E402


@pytest.mark.parametrize(
    ("value", "expected"),
    [(3_480_438, "3.48M"), (12_500, "12.5K"), (950, "950"), (2_000_000_000, "2B")],
)
def test_fmt_compact(value, expected):
    assert fmt_compact(value) == expected


def test_fmt_pct_and_int():
    assert fmt_pct(0.2351) == "23.5%"
    assert fmt_pct(0.05, signed=True) == "+5.0%"
    assert fmt_pct(-0.598, signed=True) == "-59.8%"
    assert fmt_int(12345.6) == "12,346"


def test_charts_use_shared_style_and_model_colors():
    df = pd.DataFrame(
        {"week": [1, 2, 1, 2], "orders": [5, 6, 7, 8], "model": ["lgbm"] * 2 + ["naive"] * 2}
    )
    fig = line_chart(df, "week", "orders", color="model", title="t")
    colors = {trace.name: trace.line.color for trace in fig.data}
    assert colors == {"lgbm": MODEL_COLORS["lgbm"], "naive": MODEL_COLORS["naive"]}
    assert fig.layout.template.layout.paper_bgcolor is not None
    bar = bar_chart(df, "model", "orders", horizontal=True)
    assert bar.data[0].orientation == "h"
    assert style_figure(bar, height=200).layout.height == 200
