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


def test_expanding_folds_cover_last_weeks_without_overlap():
    from wastewise.models.split import expanding_folds

    folds = expanding_folds(135, n_folds=4, fold_weeks=10)
    assert [val for _, val in folds] == [(96, 105), (106, 115), (116, 125), (126, 135)]
    assert all(train == (1, val[0] - 1) for train, val in folds)


def test_expanding_folds_require_enough_training_weeks():
    from wastewise.models.split import expanding_folds

    with pytest.raises(ValueError, match="fewer than"):
        expanding_folds(60, n_folds=2, fold_weeks=10, min_train_weeks=52)
