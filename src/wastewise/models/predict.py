"""Holdout predictions for every model and baseline.

The final LightGBM and Ridge models are refit on train + validation (weeks up to the end of
validation) and predict the untouched holdout weeks. LightGBM uses the tuned parameters
(reports/best_params.json) and the number of rounds found by early stopping on validation.
Baselines are computed on the full feature table so their look-back works across the boundary.

Usage:
    python -m wastewise.models.predict
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal, overload

import lightgbm as lgb
import pandas as pd

from wastewise.config import PROCESSED_DATA_DIR, TARGET_COL
from wastewise.models.alternative import predict_ridge, train_ridge
from wastewise.models.baselines import BASELINES, add_baseline_forecasts
from wastewise.models.split import SplitWeeks, time_split
from wastewise.models.train import predict_orders, train_lightgbm
from wastewise.utils.log import setup_logging

logger = logging.getLogger(__name__)

PREDICTIONS_FILE = "holdout_predictions.parquet"
VALIDATION_PREDICTIONS_FILE = "validation_predictions.parquet"
ID_COLS = [
    "week",
    "center_id",
    "meal_id",
    "category",
    "cuisine",
    "center_type",
    "region_code",
    "checkout_price",
    "base_price",
]
FORECAST_COLS = [f"fc_{name}" for name in BASELINES] + ["fc_ridge", "fc_lgbm"]


def select_rounds(parts: dict[str, pd.DataFrame], params: dict) -> int:
    """Number of boosting rounds: best iteration of early stopping on the validation weeks."""
    model = train_lightgbm(parts["train"], parts["validation"], params=params)
    return int(model.best_iteration)


@overload
def predict_holdout(
    features: pd.DataFrame,
    params: dict | None = ...,
    rounds: int | None = ...,
    return_model: Literal[False] = ...,
) -> tuple[pd.DataFrame, SplitWeeks, int]: ...


@overload
def predict_holdout(
    features: pd.DataFrame,
    params: dict | None = ...,
    rounds: int | None = ...,
    *,
    return_model: Literal[True],
) -> tuple[pd.DataFrame, SplitWeeks, int, lgb.Booster]: ...


def predict_holdout(
    features: pd.DataFrame,
    params: dict | None = None,
    rounds: int | None = None,
    return_model: bool = False,
) -> tuple[pd.DataFrame, SplitWeeks, int] | tuple[pd.DataFrame, SplitWeeks, int, lgb.Booster]:
    """Refit final models on weeks before the holdout and return holdout forecasts.

    Returns (predictions, split weeks, LightGBM rounds used), plus the refit LightGBM booster
    when ``return_model`` is True.
    """
    with_baselines = add_baseline_forecasts(features)
    parts, weeks = time_split(with_baselines)
    params = params or {}
    rounds = rounds or select_rounds(parts, params)

    fit_data = pd.concat([parts["train"], parts["validation"]])
    holdout = parts["holdout"]
    lgbm = train_lightgbm(fit_data, params=params, num_boost_round=rounds)
    ridge = train_ridge(fit_data)

    out = holdout[ID_COLS + [TARGET_COL] + [f"fc_{name}" for name in BASELINES]].copy()
    out["fc_ridge"] = predict_ridge(ridge, holdout)
    out["fc_lgbm"] = predict_orders(lgbm, holdout)
    result = (out.reset_index(drop=True), weeks, rounds)
    return (*result, lgbm) if return_model else result


def predict_validation(
    features: pd.DataFrame, params: dict | None = None, rounds: int | None = None
) -> pd.DataFrame:
    """Forecasts for the validation weeks from models trained on the training weeks only.

    Used to choose stocking buffers without looking at the holdout.
    """
    with_baselines = add_baseline_forecasts(features)
    parts, _ = time_split(with_baselines)
    params = params or {}
    rounds = rounds or select_rounds(parts, params)
    lgbm = train_lightgbm(parts["train"], params=params, num_boost_round=rounds)
    ridge = train_ridge(parts["train"])
    val = parts["validation"]
    out = val[ID_COLS + [TARGET_COL] + [f"fc_{name}" for name in BASELINES]].copy()
    out["fc_ridge"] = predict_ridge(ridge, val)
    out["fc_lgbm"] = predict_orders(lgbm, val)
    return out.reset_index(drop=True)


def load_validation_predictions(processed_dir: Path = PROCESSED_DATA_DIR) -> pd.DataFrame:
    """Read validation predictions written by ``main``."""
    path = Path(processed_dir) / VALIDATION_PREDICTIONS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run `make predict` first.")
    return pd.read_parquet(path)


def load_predictions(processed_dir: Path = PROCESSED_DATA_DIR) -> pd.DataFrame:
    """Read holdout predictions written by ``main``."""
    path = Path(processed_dir) / PREDICTIONS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run `make predict` first.")
    return pd.read_parquet(path)


def main() -> None:
    setup_logging()
    from wastewise.features.build import load_features
    from wastewise.models.evaluate import evaluate
    from wastewise.models.train import save_model
    from wastewise.models.tune import load_best_params

    tuned = load_best_params()
    params = tuned[0] if tuned else None
    predictions, weeks, rounds, lgbm = predict_holdout(load_features(), params, return_model=True)
    save_model(
        lgbm,
        {"params": params, "fit_weeks": (weeks.train[0], weeks.validation[1]), "rounds": rounds},
        name="lgbm_final",
    )
    out_path = PROCESSED_DATA_DIR / PREDICTIONS_FILE
    predictions.to_parquet(out_path, index=False)
    predict_validation(load_features(), params, rounds).to_parquet(
        PROCESSED_DATA_DIR / VALIDATION_PREDICTIONS_FILE, index=False
    )
    logger.info("%s; LightGBM refit with %d rounds", weeks.describe(), rounds)
    logger.info("Wrote %s holdout predictions to %s", f"{len(predictions):,}", out_path)
    for col in FORECAST_COLS:
        scores = evaluate(predictions[TARGET_COL], predictions[col])
        logger.info("%-18s %s", col, ", ".join(f"{k}={v:.4f}" for k, v in scores.items()))


if __name__ == "__main__":
    main()
