"""LightGBM training on log1p(num_orders).

Training on the log scale matches the skewed target (EDA section 3) and makes the L2 objective
equivalent to minimising RMSLE. Predictions are mapped back with expm1 and clipped at 0.

Usage:
    python -m wastewise.models.train
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from wastewise.config import RANDOM_SEED, TARGET_COL
from wastewise.features.build import categorical_feature_names, feature_columns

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
    valid_sets, callbacks = [], [lgb.log_evaluation(period=0)]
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


def main() -> None:
    from wastewise.features.build import load_features
    from wastewise.models.evaluate import evaluate
    from wastewise.models.split import time_split

    parts, weeks = time_split(load_features())
    print(weeks.describe())
    model = train_lightgbm(parts["train"], parts["validation"])
    print(f"best iteration: {model.best_iteration}")
    scores = evaluate(parts["validation"][TARGET_COL], predict_orders(model, parts["validation"]))
    print("validation:", {k: round(v, 4) for k, v in scores.items()})


if __name__ == "__main__":
    main()
