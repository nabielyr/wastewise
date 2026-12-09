"""Tests for the Ridge comparison model on synthetic data."""

import numpy as np

from wastewise.models.alternative import predict_ridge, train_ridge


def test_ridge_trains_and_predicts_non_negative(feature_panel):
    train = feature_panel[feature_panel["week"] <= 30]
    valid = feature_panel[feature_panel["week"] > 30]
    model = train_ridge(train)
    pred = predict_ridge(model, valid)
    assert pred.shape == (len(valid),)
    assert np.isfinite(pred).all() and (pred >= 0).all()


def test_ridge_beats_constant_forecast(feature_panel):
    train = feature_panel[feature_panel["week"] <= 30]
    valid = feature_panel[feature_panel["week"] > 30]
    pred = predict_ridge(train_ridge(train), valid)
    actual = valid["num_orders"].to_numpy()
    constant = np.full_like(actual, train["num_orders"].median(), dtype=float)
    assert np.abs(pred - actual).mean() < np.abs(constant - actual).mean()
