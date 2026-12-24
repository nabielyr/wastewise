"""LightGBM training on log1p(num_orders).

Training on the log scale matches the skewed target (EDA section 3) and makes the L2 objective
equivalent to minimising RMSLE. Predictions are mapped back with expm1 and clipped at 0.

Usage:
    python -m wastewise.models.train
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from wastewise.config import MODELS_DIR, RANDOM_SEED, TARGET_COL
from wastewise.features.build import categorical_feature_names, feature_columns
from wastewise.models.split import Fold
from wastewise.utils.log import setup_logging

logger = logging.getLogger(__name__)

DEFAULT_PARAMS: dict = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbosity": -1,
    "seed": RANDOM_SEED,
    "num_threads": 0,
}
NUM_BOOST_ROUND = 2000
EARLY_STOPPING_ROUNDS = 100


def prepare_xy(
    df: pd.DataFrame, features: list[str] | None = None
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return the model matrix and the log1p target."""
    features = features or feature_columns(df)
    return df[features], np.log1p(df[TARGET_COL].to_numpy(dtype="float64"))


def train_lightgbm(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame | None = None,
    params: dict | None = None,
    num_boost_round: int = NUM_BOOST_ROUND,
    early_stopping_rounds: int = EARLY_STOPPING_ROUNDS,
    features: list[str] | None = None,
) -> lgb.Booster:
    """Train LightGBM on ``train_df``; early-stop on ``valid_df`` when it is given.

    Without a validation set the model trains for exactly ``num_boost_round`` rounds (use the best
    iteration found earlier when refitting on train + validation).
    """
    params = {**DEFAULT_PARAMS, **(params or {})}
    features = features or feature_columns(train_df)
    categorical = [c for c in categorical_feature_names() if c in features]

    x_train, y_train = prepare_xy(train_df, features)
    train_set = lgb.Dataset(x_train, y_train, categorical_feature=categorical, free_raw_data=False)
    valid_sets: list[lgb.Dataset] = []
    callbacks: list[Callable] = [lgb.log_evaluation(period=0)]
    if valid_df is not None:
        x_valid, y_valid = prepare_xy(valid_df, features)
        valid_sets = [lgb.Dataset(x_valid, y_valid, reference=train_set)]
        callbacks.append(lgb.early_stopping(early_stopping_rounds, verbose=False))

    return lgb.train(
        params,
        train_set,
        num_boost_round=num_boost_round,
        valid_sets=valid_sets,
        callbacks=callbacks,
    )


def predict_orders(model: lgb.Booster, df: pd.DataFrame) -> np.ndarray:
    """Predict orders on the original scale (expm1 of the log prediction, clipped at 0)."""
    features = model.feature_name()
    log_pred = model.predict(df[features], num_iteration=model.best_iteration or None)
    return np.clip(np.expm1(log_pred), 0, None)


def save_model(
    model: lgb.Booster, metadata: dict, model_dir: Path = MODELS_DIR, name: str = "lgbm"
) -> Path:
    """Write the booster as text plus a JSON metadata file; return the model path."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{name}_model.txt"
    model.save_model(str(model_path), num_iteration=model.best_iteration or None)
    meta = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_file": model_path.name,
        "best_iteration": model.best_iteration,
        "num_trees": model.num_trees(),
        "features": model.feature_name(),
        **metadata,
    }
    (model_dir / f"{name}_metadata.json").write_text(
        json.dumps(meta, indent=2, default=str), encoding="utf-8"
    )
    return model_path


def load_model(model_dir: Path = MODELS_DIR, name: str = "lgbm") -> tuple[lgb.Booster, dict]:
    """Load a booster and its metadata saved by ``save_model``."""
    model_dir = Path(model_dir)
    model_path = model_dir / f"{name}_model.txt"
    if not model_path.is_file():
        raise FileNotFoundError(f"{model_path} not found. Run `make train` first.")
    meta = json.loads((model_dir / f"{name}_metadata.json").read_text(encoding="utf-8"))
    return lgb.Booster(model_file=str(model_path)), meta


def main() -> None:
    setup_logging()
    from wastewise.features.build import load_features
    from wastewise.models.evaluate import evaluate
    from wastewise.models.split import time_split
    from wastewise.models.tune import load_best_params

    parts, weeks = time_split(load_features())
    logger.info(weeks.describe())
    tuned = load_best_params()
    params = tuned[0] if tuned else {}
    logger.info("%s parameters: %s", "Tuned" if tuned else "Default", params)
    model = train_lightgbm(parts["train"], parts["validation"], params=params)
    logger.info("Best iteration: %d", model.best_iteration)
    scores = evaluate(parts["validation"][TARGET_COL], predict_orders(model, parts["validation"]))
    logger.info("Validation: %s", {k: round(v, 4) for k, v in scores.items()})

    path = save_model(
        model,
        {
            "params": {**DEFAULT_PARAMS, **params},
            "target": f"log1p({TARGET_COL})",
            "train_weeks": weeks.train,
            "validation_weeks": weeks.validation,
            "validation_metrics": scores,
        },
    )
    logger.info("Saved model to %s", path)


def cross_validate(
    df: pd.DataFrame,
    folds: list[Fold],
    params: dict | None = None,
    num_boost_round: int = 300,
) -> pd.DataFrame:
    """Expanding-window CV with a fixed number of rounds (no early stopping on the fold itself).

    Returns one row per fold with LightGBM metrics and, for reference, the naive baseline's WAPE
    on the same fold. ``df`` must contain the baseline column ``fc_naive``.
    """
    from wastewise.models.evaluate import evaluate, wape

    rows = []
    for (train_lo, train_hi), (val_lo, val_hi) in folds:
        train_part = df[df["week"].between(train_lo, train_hi)]
        val_part = df[df["week"].between(val_lo, val_hi)]
        model = train_lightgbm(train_part, params=params, num_boost_round=num_boost_round)
        scores = evaluate(val_part[TARGET_COL], predict_orders(model, val_part))
        rows.append(
            {
                "fold": f"{val_lo}-{val_hi}",
                "train_rows": len(train_part),
                "val_rows": len(val_part),
                **scores,
                "naive_WAPE": wape(val_part[TARGET_COL], val_part["fc_naive"]),
            }
        )
    return pd.DataFrame(rows).set_index("fold")


if __name__ == "__main__":
    main()
