"""Tests for the time-based split."""

import pandas as pd
import pytest

from wastewise.models.split import split_weeks, time_split


def test_default_split_on_full_dataset_range():
    weeks = split_weeks(1, 145)
    assert weeks.train == (1, 125)
    assert weeks.validation == (126, 135)
    assert weeks.holdout == (136, 145)


def test_time_split_partitions_rows_without_overlap():
    df = pd.DataFrame({"week": list(range(1, 41)) * 2, "num_orders": range(80)})
    parts, weeks = time_split(df, validation_weeks=5, holdout_weeks=5)
    assert weeks.describe() == "train weeks 1-30, validation weeks 31-35, holdout weeks 36-40"
    assert sum(len(p) for p in parts.values()) == len(df)
    assert parts["train"]["week"].max() < parts["validation"]["week"].min()
    assert parts["validation"]["week"].max() < parts["holdout"]["week"].min()


def test_too_few_weeks_raises():
    with pytest.raises(ValueError, match="not enough weeks"):
        split_weeks(1, 15, validation_weeks=10, holdout_weeks=5)
