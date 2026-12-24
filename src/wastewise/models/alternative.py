"""Ridge regression on log1p(num_orders) as a simple, transparent comparison model.

Missing lag values are imputed with the training median plus a missing-indicator, categorical
features are one-hot encoded and numeric features standardised. Lag and aggregate features are
log1p-transformed first so the linear model works on the same scale as the target.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from wastewise.config import TARGET_COL
from wastewise.features.build import categorical_feature_names, feature_columns
from wastewise.utils.log import setup_logging

logger = logging.getLogger(__name__)

# Demand-scale columns that are log1p-transformed before the linear model
LOG_PREFIXES = ("orders_", "meal_mean", "center_mean", "category_mean")


def _split_columns(features: list[str]) -> tuple[list[str], list[str], list[str]]:
    cats = [c for c in categorical_feature_names() if c in features]
    numeric = [c for c in features if c not in cats]
    logged = [c for c in numeric if c.startswith(LOG_PREFIXES)]
    plain = [c for c in numeric if c not in logged]
    return logged, plain, cats


def _log1p_nonneg(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(x, 0, None))


def build_ridge(features: list[str], alpha: float = 1.0) -> Pipeline:
    """Create the preprocessing + Ridge pipeline for the given feature columns."""
    logged, plain, cats = _split_columns(features)
    numeric_steps = [
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ]
    preprocess = ColumnTransformer(
        [
            (
                "logged",
                Pipeline([("log", FunctionTransformer(_log1p_nonneg)), *numeric_steps]),
                logged,
            ),
            ("plain", Pipeline(numeric_steps), plain),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cats),
        ]
    )
    return Pipeline([("prep", preprocess), ("ridge", Ridge(alpha=alpha))])


def train_ridge(train_df: pd.DataFrame, alpha: float = 1.0) -> Pipeline:
    """Fit the Ridge pipeline on ``train_df`` with a log1p target."""
    features = feature_columns(train_df)
    x = train_df[features].astype({c: "object" for c in _split_columns(features)[2]})
    model = build_ridge(features, alpha)
    model.fit(x, np.log1p(train_df[TARGET_COL].to_numpy(dtype="float64")))
    return model


def predict_ridge(model: Pipeline, df: pd.DataFrame) -> np.ndarray:
    """Predict orders on the original scale (expm1, clipped at 0)."""
    features = list(model.feature_names_in_)
    cats = _split_columns(features)[2]
    x = df[features].astype({c: "object" for c in cats})
    return np.clip(np.expm1(model.predict(x)), 0, None)


def main() -> None:
    setup_logging()
    from wastewise.features.build import load_features
    from wastewise.models.evaluate import evaluate
    from wastewise.models.split import time_split

    parts, weeks = time_split(load_features())
    logger.info(weeks.describe())
    model = train_ridge(parts["train"])
    scores = evaluate(parts["validation"][TARGET_COL], predict_ridge(model, parts["validation"]))
    logger.info("Ridge validation: %s", {k: round(v, 4) for k, v in scores.items()})


if __name__ == "__main__":
    main()
