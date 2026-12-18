"""Tests for the paired cross-validation of candidate models."""

import pandas as pd
import pytest

from wastewise.models.baselines import add_baseline_forecasts
from wastewise.models.compare import cv_compare, summarize_cv

SMALL = {"num_leaves": 7, "min_data_in_leaf": 5, "num_threads": 1}


def test_cv_compare_scores_every_model_on_every_fold(feature_panel):
    data = add_baseline_forecasts(feature_panel)
    folds = [((1, 30), (31, 35)), ((1, 35), (36, 40))]
    cv = cv_compare(data, folds, SMALL, rounds=20)
    assert cv.groupby("model")["fold"].nunique().to_dict() == {
        "naive": 2,
        "ridge": 2,
        "lgbm": 2,
        "lgbm_tweedie": 2,
    }


def test_summarize_cv_counts_fold_wins():
    cv = pd.DataFrame(
        {
            "fold": ["a", "b"] * 2,
            "model": ["ridge"] * 2 + ["lgbm"] * 2,
            "WAPE": [0.30, 0.32, 0.28, 0.33],
            "bias_pct": [0.0, 0.0, -0.1, -0.1],
        }
    )
    table = summarize_cv(cv)
    assert table.loc["lgbm", "folds_better_than_ridge"] == 1
    assert table.loc["ridge", "mean"] == pytest.approx(0.31)
