"""Tests for non-UI helpers of the dashboard components."""

import io
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from components.charts import MODEL_COLORS, bar_chart, line_chart, style_figure, wrap_label  # noqa: E402
from components.ui import csv_bytes, fmt_compact, fmt_decimal, fmt_int, fmt_pct  # noqa: E402


@pytest.mark.parametrize(
    ("value", "english", "indonesian"),
    [
        (3_480_438, "3.48M", "3,48 juta"),
        (12_500, "12.5K", "12,5 ribu"),
        (950, "950", "950"),
        (2_000_000_000, "2B", "2 miliar"),
    ],
)
def test_fmt_compact(value, english, indonesian):
    assert fmt_compact(value, "en") == english
    assert fmt_compact(value, "id") == indonesian


def test_fmt_pct_and_int():
    assert fmt_pct(0.2351, lang="en") == "23.5%"
    assert fmt_pct(0.2351, lang="id") == "23,5%"
    assert fmt_pct(0.05, signed=True, lang="en") == "+5.0%"
    assert fmt_pct(-0.598, signed=True, lang="en") == "-59.8%"
    assert fmt_int(12345.6, "en") == "12,346"
    assert fmt_int(12345.6, "id") == "12.346"
    assert fmt_decimal(0.4694, lang="id") == "0,469"


def test_line_chart_colors_follow_the_model():
    df = pd.DataFrame({"week": [1, 2], "a": [5, 6], "b": [7, 8]})
    fig = line_chart(df, "week", {"naive": "a", "lgbm": "b"}, "week", "orders")
    assert [trace.line.color for trace in fig.data] == [MODEL_COLORS["naive"], MODEL_COLORS["lgbm"]]
    assert fig.data[0].line.dash == "dash"
    only_lgbm = line_chart(df, "week", {"lgbm": "b"}, "week", "orders")
    assert only_lgbm.data[0].line.color == MODEL_COLORS["lgbm"]
    assert only_lgbm.layout.showlegend is False


def test_bar_chart_is_horizontal_with_first_label_on_top():
    fig = bar_chart(["a", "b"], [1, 2], "x")
    assert fig.data[0].orientation == "h"
    assert fig.layout.yaxis.autorange == "reversed"
    assert style_figure(fig, height=200).layout.height == 200


def test_csv_export_roundtrip():
    df = pd.DataFrame({"category": ["Rice Bowl", "Café"], "num_orders": [13, 27]})
    pd.testing.assert_frame_equal(pd.read_csv(io.BytesIO(csv_bytes(df))), df)


def test_long_labels_wrap_and_labelled_bars_hide_ticks():
    assert wrap_label("Center") == "Center"
    assert wrap_label("Meal average, last week, all centers").count("<br>") == 1
    assert bar_chart(["a"], [1], "x", text=["1"]).layout.xaxis.showticklabels is False
