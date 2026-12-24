"""Paired cross-validation of the candidate models on the same expanding-window folds.

A single holdout window can favour one model by chance, so models are also compared fold by fold
inside weeks 1-135 (the holdout is never used). LightGBM and Ridge train on log1p(orders); the
Tweedie variant trains on raw orders and is included because the log target under-forecasts.

Usage:
    python -m wastewise.models.compare
"""

from __future__ import annotations

import logging

import lightgbm as lgb
import numpy as np
import pandas as pd

from wastewise.config import REPORTS_DIR, TARGET_COL
from wastewise.features.build import categorical_feature_names, feature_columns
from wastewise.models.alternative import predict_ridge, train_ridge
from wastewise.models.evaluate import evaluate
from wastewise.models.split import Fold
from wastewise.models.train import DEFAULT_PARAMS, predict_orders, train_lightgbm
from wastewise.utils.log import setup_logging

logger = logging.getLogger(__name__)

CV_COMPARISON_FILE = "cv_model_comparison.csv"
TWEEDIE_PARAMS = {"objective": "tweedie", "tweedie_variance_power": 1.5}


def _tweedie_forecast(
    train: pd.DataFrame, valid: pd.DataFrame, params: dict, rounds: int
) -> np.ndarray:
    features = feature_columns(train)
    data = lgb.Dataset(
        train[features],
        train[TARGET_COL].astype("float64"),
        categorical_feature=categorical_feature_names(),
    )
    model = lgb.train({**DEFAULT_PARAMS, **params, **TWEEDIE_PARAMS}, data, rounds)
    return np.asarray(model.predict(valid[features]))


def cv_compare(
    df: pd.DataFrame, folds: list[Fold], params: dict | None = None, rounds: int = 319
) -> pd.DataFrame:
    """Metrics per fold and model. ``df`` needs the baseline column ``fc_naive``."""
    params = params or {}
    rows = []
    for (train_lo, train_hi), (val_lo, val_hi) in folds:
        train = df[df["week"].between(train_lo, train_hi)]
        valid = df[df["week"].between(val_lo, val_hi)]
        booster = train_lightgbm(train, params=params, num_boost_round=rounds)
        forecasts: dict[str, np.ndarray | pd.Series] = {
            "naive": valid["fc_naive"],
            "ridge": predict_ridge(train_ridge(train), valid),
            "lgbm": predict_orders(booster, valid),
            "lgbm_tweedie": _tweedie_forecast(train, valid, params, rounds),
        }
        for model, forecast in forecasts.items():
            scores = evaluate(valid[TARGET_COL], forecast)
            rows.append({"fold": f"{val_lo}-{val_hi}", "model": model, **scores})
    return pd.DataFrame(rows)


def summarize_cv(cv: pd.DataFrame, metric: str = "WAPE", reference: str = "ridge") -> pd.DataFrame:
    """Mean and std of ``metric`` per model, and in how many folds it beats ``reference``."""
    wide = cv.pivot(index="fold", columns="model", values=metric)
    return pd.DataFrame(
        {
            "mean": wide.mean(),
            "std": wide.std(),
            "bias_pct": cv.groupby("model")["bias_pct"].mean(),
            f"folds_better_than_{reference}": wide.lt(wide[reference], axis=0).sum(),
        }
    ).sort_values("mean")


def main() -> None:
    setup_logging()
    from wastewise.features.build import load_features
    from wastewise.models.baselines import add_baseline_forecasts
    from wastewise.models.split import expanding_folds, split_weeks
    from wastewise.models.tune import load_best_params

    features = load_features()
    weeks = split_weeks(int(features["week"].min()), int(features["week"].max()))
    data = add_baseline_forecasts(features)
    tuned = load_best_params()
    cv = cv_compare(data, expanding_folds(weeks.validation[1]), tuned[0] if tuned else None)
    cv.round(6).to_csv(REPORTS_DIR / CV_COMPARISON_FILE, index=False)
    logger.info("Paired cross validation:\n%s", summarize_cv(cv).round(4).to_string())


if __name__ == "__main__":
    main()
