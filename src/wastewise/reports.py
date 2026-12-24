"""Build every result table in reports/ from the saved predictions, without the notebooks.

The notebooks explain these numbers; this module is what the pipeline runs, so the dashboard can
be rebuilt from the raw data with ``make pipeline``. Two results come from longer runs of their
own: the tuned parameters (``models.tune``) and the paired cross-validation (``models.compare``).

Usage:
    python -m wastewise.reports
"""

from __future__ import annotations

import logging
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from wastewise.config import HOLDOUT_WEEKS, REPORTS_DIR, TARGET_COL, TIME_COL
from wastewise.models.analysis import (
    compare_segments,
    feature_importance,
    shap_summary,
    shap_values,
    volume_errors,
)
from wastewise.models.baselines import BASELINES
from wastewise.models.evaluate import evaluate
from wastewise.models.predict import FORECAST_COLS
from wastewise.simulation.optimize import equal_service_comparison, rolling_buffer_comparison
from wastewise.simulation.policies import compare_policies, tradeoff_curve
from wastewise.utils.log import setup_logging

logger = logging.getLogger(__name__)


def model_scores(validation: pd.DataFrame, holdout: pd.DataFrame) -> pd.DataFrame:
    """Every metric for every forecast on the validation and holdout weeks."""
    rows = [
        {
            "split": split,
            "model": col.removeprefix("fc_"),
            **evaluate(frame[TARGET_COL], frame[col]),
        }
        for split, frame in (("validation", validation), ("holdout", holdout))
        for col in FORECAST_COLS
    ]
    return pd.DataFrame(rows)


def bias_correction(validation: pd.DataFrame, holdout: pd.DataFrame) -> pd.DataFrame:
    """Holdout metrics before and after scaling by k = actual / forecast on validation."""
    rows = []
    for model in ("lgbm", "ridge"):
        col = f"fc_{model}"
        k = float(validation[TARGET_COL].sum() / validation[col].sum())
        for version, factor in (("raw", 1.0), ("scaled", k)):
            scores = evaluate(holdout[TARGET_COL], factor * holdout[col])
            rows.append({"model": model, "version": version, "k": k, **scores})
    return pd.DataFrame(rows)


def build_reports(
    features: pd.DataFrame, validation: pd.DataFrame, holdout: pd.DataFrame, model: lgb.Booster
) -> dict[str, pd.DataFrame]:
    """Return all result tables by file name.

    ``features`` is the full feature table, ``model`` the LightGBM refit on the weeks before the
    holdout, and the two prediction tables come from ``models.predict``.
    """
    holdout_start = int(features[TIME_COL].max()) - HOLDOUT_WEEKS + 1
    history = features[features[TIME_COL] < holdout_start]
    contributions, _, _ = shap_values(model, features[features[TIME_COL] >= holdout_start])

    scores = model_scores(validation, holdout)
    equal_service = equal_service_comparison(holdout, holdout)
    validation_tuned = equal_service_comparison(validation, holdout)
    rolling, buffers = rolling_buffer_comparison(validation, holdout)
    return {
        "baseline_results.csv": scores[scores["model"].isin(list(BASELINES))],
        "model_comparison.csv": scores,
        "bias_correction.csv": bias_correction(validation, holdout),
        "errors_by_category.csv": compare_segments(holdout, "category").reset_index(),
        "errors_by_volume.csv": volume_errors(holdout, history).reset_index(),
        "feature_importance.csv": feature_importance(model),
        "shap_summary.csv": shap_summary(contributions).rename_axis("feature").reset_index(),
        "sim_policies_buffer0.csv": compare_policies(holdout).reset_index(),
        "sim_policies_equal_service_95.csv": equal_service.reset_index(),
        "sim_policies_validation_tuned_95.csv": validation_tuned.reset_index(),
        "sim_policies_rolling_95.csv": rolling.reset_index(),
        "sim_rolling_buffers.csv": buffers,
        "sim_tradeoff_curve.csv": tradeoff_curve(holdout),
    }


def write_reports(tables: dict[str, pd.DataFrame], reports_dir: Path = REPORTS_DIR) -> None:
    """Write each table as CSV with 6 decimals and Unix line endings."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.round(6).to_csv(reports_dir / name, index=False, lineterminator="\n")


def main() -> None:
    from wastewise.features.build import load_features
    from wastewise.models.predict import load_predictions, load_validation_predictions
    from wastewise.models.train import load_model

    setup_logging()
    model, _ = load_model(name="lgbm_final")
    tables = build_reports(
        load_features(), load_validation_predictions(), load_predictions(), model
    )
    write_reports(tables)
    logger.info("Wrote %d result tables to %s", len(tables), REPORTS_DIR)


if __name__ == "__main__":
    main()
