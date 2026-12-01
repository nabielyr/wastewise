"""Tests for schema and sanity validation, including deliberately broken data."""

from pathlib import Path

import pandas as pd
import pytest

from wastewise.data.clean import clean
from wastewise.data.load import load_merged_train
from wastewise.data.validate import (
    DataValidationError,
    check_schema,
    find_problems,
    validate,
)

FIXTURE_RAW = Path(__file__).parent / "fixtures" / "raw"


@pytest.fixture
def valid_df():
    out, _ = clean(load_merged_train(FIXTURE_RAW))
    return out


def test_cleaned_fixture_is_valid(valid_df):
    assert find_problems(valid_df) == []
    assert validate(valid_df) is valid_df


def test_missing_column_is_reported(valid_df):
    problems = check_schema(valid_df.drop(columns=["cuisine"]))
    assert problems == ["missing column 'cuisine'"]


def test_wrong_dtype_is_reported(valid_df):
    broken = valid_df.astype({"category": "object", "num_orders": "float64"})
    problems = check_schema(broken)
    assert any("'category' should be category" in p for p in problems)
    assert any("'num_orders' should be integer" in p for p in problems)


@pytest.mark.parametrize(
    ("column", "value", "expected"),
    [
        ("num_orders", -5, "num_orders < 0"),
        ("checkout_price", 0.0, "checkout_price <= 0"),
        ("base_price", -10.0, "base_price <= 0"),
        ("op_area", 0.0, "op_area <= 0"),
        ("homepage_featured", 3, "homepage_featured not in {0, 1}"),
    ],
)
def test_bad_values_are_reported(valid_df, column, value, expected):
    broken = valid_df.copy()
    broken.loc[0, column] = value
    problems = find_problems(broken)
    assert f"1 row(s): {expected}" in problems


def test_zero_orders_are_allowed(valid_df):
    ok = valid_df.copy()
    ok.loc[0, "num_orders"] = 0
    assert find_problems(ok) == []


def test_missing_values_are_reported(valid_df):
    broken = valid_df.copy()
    broken["checkout_price"] = broken["checkout_price"].astype("float64")
    broken.loc[1, "checkout_price"] = float("nan")
    assert "1 row(s): missing values in required columns" in find_problems(broken)


def test_duplicate_keys_are_reported(valid_df):
    broken = pd.concat([valid_df, valid_df.iloc[[0]]], ignore_index=True)
    assert any("duplicated (week, center_id, meal_id)" in p for p in find_problems(broken))


def test_non_consecutive_weeks_are_reported(valid_df):
    broken = valid_df.copy()
    broken.loc[broken["week"] == 2, "week"] = 4
    problems = find_problems(broken)
    assert any("missing weeks: [2, 3]" in p for p in problems)


def test_unsorted_series_are_reported(valid_df):
    broken = valid_df.iloc[::-1].reset_index(drop=True)
    assert any("series not sorted by week" in p for p in find_problems(broken))


def test_validate_raises_with_all_problems(valid_df):
    broken = valid_df.drop(columns=["op_area"]).copy()
    broken.loc[0, "num_orders"] = -1
    with pytest.raises(DataValidationError) as exc:
        validate(broken)
    message = str(exc.value)
    assert "missing column 'op_area'" in message
    assert "num_orders < 0" in message
