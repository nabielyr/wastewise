"""Tests for the dashboard data loaders (run against the committed data/app artifacts)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from components import data  # noqa: E402


def test_summary_has_headline_numbers():
    summary = data.load_summary()
    assert {"wape", "waste_cut_vs_naive", "equal_service_fill_rate"} <= set(summary)
    assert 0 < summary["wape"]["lgbm"] < 1


def test_demand_and_predictions_load():
    demand = data.load_demand()
    assert {"week", "center_id", "meal_id", "num_orders"} <= set(demand.columns)
    holdout = data.load_predictions("holdout")
    validation = data.load_predictions("validation")
    assert holdout["week"].min() > validation["week"].max()
    assert {"fc_naive", "fc_ridge", "fc_lgbm"} <= set(holdout.columns)


def test_report_loads():
    table = data.load_report("model_comparison.csv")
    assert {"split", "model", "WAPE"} <= set(table.columns)


def test_missing_artifact_has_clear_error(tmp_path):
    with pytest.raises(data.ArtifactMissingError, match="make app-data"):
        data.artifact_path("nope.csv", tmp_path)


def test_unknown_split_raises():
    with pytest.raises(ValueError, match="split"):
        data.load_predictions("test")
