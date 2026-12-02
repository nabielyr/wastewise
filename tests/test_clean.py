"""Tests for the cleaning rules."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wastewise.data.clean import (
    MIN_PRICE_RATIO,
    build_clean_dataset,
    clean,
    drop_invalid_rows,
    flag_price_anomalies,
    load_clean,
)
from wastewise.data.load import save_merged_train
from wastewise.data.validate import find_problems

FIXTURE_RAW = Path(__file__).parent / "fixtures" / "raw"


def make_orders(**overrides):
    """Three valid rows for one series; keyword lists override columns."""
    data = {
        "id": [1, 2, 3],
        "week": [1, 2, 3],
        "center_id": [10, 10, 10],
        "meal_id": [1885, 1885, 1885],
        "checkout_price": [100.0, 95.0, 110.0],
        "base_price": [100.0, 100.0, 100.0],
        "emailer_for_promotion": [0, 1, 0],
        "homepage_featured": [0, 0, 1],
        "num_orders": [50, 80, 60],
    }
    data.update(overrides)
    return pd.DataFrame(data)


def test_clean_data_passes_through_unchanged():
    df = make_orders()
    out, report = clean(df)
    assert report.rows_in == report.rows_out == 3
    assert all(v == 0 for v in report.dropped.values())
    assert out["num_orders"].tolist() == [50, 80, 60]


def test_clean_drops_id_and_adds_flag():
    out, _ = clean(make_orders())
    assert "id" not in out.columns
    assert out["price_anomaly"].dtype == bool


@pytest.mark.parametrize(
    ("overrides", "rule"),
    [
        ({"checkout_price": [100.0, 0.0, 110.0]}, "non_positive_price"),
        ({"base_price": [100.0, -1.0, 100.0]}, "non_positive_price"),
        ({"num_orders": [50, 0, 60]}, "non_positive_orders"),
        ({"emailer_for_promotion": [0, 2, 0]}, "invalid_promo_flag"),
        ({"num_orders": [50, np.nan, 60]}, "missing_required"),
    ],
)
def test_invalid_rows_are_dropped_and_counted(overrides, rule):
    out, report = clean(make_orders(**overrides))
    assert report.rows_out == 2
    assert report.dropped[rule] == 1
    assert 2 not in out["week"].tolist()


def test_row_breaking_two_rules_is_counted_once():
    df = make_orders(checkout_price=[100.0, 0.0, 110.0], num_orders=[50, 0, 60])
    report_df = drop_invalid_rows(df)
    assert len(report_df) == 2
    _, report = clean(df)
    assert sum(report.dropped.values()) == 1


def test_duplicate_keys_keep_last_occurrence():
    df = make_orders(week=[1, 2, 2], num_orders=[50, 80, 99])
    out, report = clean(df)
    assert report.dropped["duplicate_key"] == 1
    assert out.loc[out["week"] == 2, "num_orders"].item() == 99


def test_extreme_orders_are_kept():
    out, report = clean(make_orders(num_orders=[50, 24299, 60]))
    assert report.rows_out == 3
    assert out["num_orders"].max() == 24299


def test_price_anomaly_threshold():
    below = MIN_PRICE_RATIO * 100 - 1
    df = make_orders(checkout_price=[below, MIN_PRICE_RATIO * 100, 30.0])
    flagged = flag_price_anomalies(df)["price_anomaly"].tolist()
    assert flagged == [True, False, False]


def test_output_sorted_by_series_and_week_with_fresh_index():
    df = pd.concat([make_orders(center_id=[20, 20, 20]), make_orders()], ignore_index=True).sample(
        frac=1, random_state=0
    )
    out, _ = clean(df)
    assert out[["center_id", "week"]].values.tolist() == [
        [10, 1],
        [10, 2],
        [10, 3],
        [20, 1],
        [20, 2],
        [20, 3],
    ]
    assert out.index.tolist() == list(range(6))


def test_missing_weeks_are_not_filled():
    out, _ = clean(make_orders(week=[1, 2, 5]))
    assert out["week"].tolist() == [1, 2, 5]


def test_clean_does_not_modify_input():
    df = make_orders()
    before = df.copy()
    clean(df)
    pd.testing.assert_frame_equal(df, before)


def test_report_summary_mentions_counts():
    _, report = clean(make_orders(num_orders=[50, 0, 60]))
    text = report.summary()
    assert "rows in=3" in text and "non_positive_orders=1" in text


def test_build_clean_dataset_end_to_end(tmp_path):
    interim, processed = tmp_path / "interim", tmp_path / "processed"
    save_merged_train(FIXTURE_RAW, interim)
    out_path = build_clean_dataset(interim, processed)

    assert out_path == processed / "clean.parquet"
    cleaned = load_clean(processed)
    assert len(cleaned) == 6
    assert find_problems(cleaned) == []
    assert "price_anomaly" in cleaned.columns


def test_load_clean_missing_file_hint(tmp_path):
    with pytest.raises(FileNotFoundError, match="make clean-data"):
        load_clean(tmp_path)
