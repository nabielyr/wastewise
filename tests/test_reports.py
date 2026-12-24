"""Tests for the report builder: complete, and consistent with what the dashboard needs."""

import pandas as pd
import pytest

from wastewise.export import REPORT_FILES
from wastewise.models.predict import predict_holdout, predict_validation
from wastewise.reports import bias_correction, build_reports, write_reports

SMALL = {"num_leaves": 7, "min_data_in_leaf": 5, "num_threads": 1}
SEPARATE_RUNS = {"best_params.json", "cv_model_comparison.csv"}


def test_reports_cover_every_file_the_dashboard_exports(feature_panel, tmp_path):
    holdout, _, rounds, model = predict_holdout(feature_panel, SMALL, 30, return_model=True)
    validation = predict_validation(feature_panel, SMALL, rounds)
    tables = build_reports(feature_panel, validation, holdout, model)
    assert set(REPORT_FILES) - SEPARATE_RUNS == set(tables)
    assert all(len(table) for table in tables.values())

    write_reports(tables, tmp_path)
    saved = pd.read_csv(tmp_path / "model_comparison.csv")
    assert {"split", "model", "WAPE"} <= set(saved.columns)


def test_bias_correction_uses_the_validation_factor():
    frame = pd.DataFrame({"num_orders": [100, 200], "fc_lgbm": [80.0, 160.0]})
    frame["fc_ridge"] = frame["num_orders"].astype(float)
    table = bias_correction(frame, frame).set_index(["model", "version"])
    assert table.loc[("lgbm", "scaled"), "k"] == pytest.approx(1.25)
    assert table.loc[("lgbm", "scaled"), "bias"] == pytest.approx(0.0)
    assert table.loc[("ridge", "raw"), "MAE"] == pytest.approx(0.0)
