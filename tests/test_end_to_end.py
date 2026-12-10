"""End-to-end test: features -> training -> save/load -> holdout prediction on synthetic data."""

import numpy as np

from wastewise.models.evaluate import wape
from wastewise.models.predict import FORECAST_COLS, predict_holdout
from wastewise.models.split import expanding_folds, time_split
from wastewise.models.train import (
    cross_validate,
    load_model,
    predict_orders,
    save_model,
    train_lightgbm,
)

SMALL = {"num_leaves": 7, "min_data_in_leaf": 5, "learning_rate": 0.1, "num_threads": 1}


def test_train_save_load_predict_roundtrip(feature_panel, tmp_path):
    parts, _ = time_split(feature_panel)
    model = train_lightgbm(parts["train"], parts["validation"], params=SMALL)
    assert model.best_iteration > 0

    before = predict_orders(model, parts["holdout"])
    save_model(model, {"note": "test"}, tmp_path)
    reloaded, meta = load_model(tmp_path)
    after = predict_orders(reloaded, parts["holdout"])

    np.testing.assert_allclose(before, after, rtol=1e-6)
    assert meta["note"] == "test"
    assert meta["features"] == model.feature_name()
    assert (after >= 0).all()


def test_predict_holdout_produces_all_forecasts(feature_panel):
    predictions, weeks, rounds = predict_holdout(feature_panel, params=SMALL, rounds=50)
    assert rounds == 50
    assert predictions["week"].between(*weeks.holdout).all()
    assert len(predictions) == (feature_panel["week"].between(*weeks.holdout)).sum()
    for col in FORECAST_COLS:
        assert predictions[col].notna().all(), col
        assert (predictions[col] >= 0).all(), col


def test_model_learns_promotion_signal(feature_panel):
    predictions, _, _ = predict_holdout(feature_panel, params=SMALL, rounds=100)
    actual = predictions["num_orders"]
    assert wape(actual, predictions["fc_lgbm"]) < wape(actual, predictions["fc_naive"])


def test_cross_validate_returns_one_row_per_fold(feature_panel):
    from wastewise.models.baselines import add_baseline_forecasts

    data = add_baseline_forecasts(feature_panel)
    folds = expanding_folds(40, n_folds=2, fold_weeks=5, min_train_weeks=20)
    cv = cross_validate(data, folds, params=SMALL, num_boost_round=30)
    assert list(cv.index) == ["31-35", "36-40"]
    assert {"WAPE", "RMSLE", "naive_WAPE"} <= set(cv.columns)
