"""Error analysis of holdout forecasts: by segment, by demand volume, and model explanations.

Input is the holdout prediction table from ``wastewise.models.predict`` (one ``fc_<model>``
column per model). Every function returns a tidy DataFrame for notebooks and the dashboard.
"""

from __future__ import annotations

import pandas as pd

from wastewise.config import TARGET_COL
from wastewise.models.evaluate import evaluate_by

DEFAULT_MODELS = ("naive", "ma4", "ridge", "lgbm")
SEGMENTS = ("category", "center_type", "region_code")


def segment_errors(
    predictions: pd.DataFrame,
    by: str,
    models: tuple[str, ...] = DEFAULT_MODELS,
) -> pd.DataFrame:
    """Metrics per segment and model, long format: one row per (segment, model).

    Adds ``volume_share`` (segment's share of total actual orders) so segments can be weighed.
    """
    total = float(predictions[TARGET_COL].sum())
    frames = []
    for model in models:
        table = evaluate_by(predictions.assign(forecast=predictions[f"fc_{model}"]), by)
        table = table.assign(model=model, volume_share=table["actual_total"] / total)
        frames.append(table.reset_index().rename(columns={"segment": by}))
    return pd.concat(frames, ignore_index=True)


def compare_segments(
    predictions: pd.DataFrame,
    by: str,
    metric: str = "WAPE",
    models: tuple[str, ...] = DEFAULT_MODELS,
    reference: str = "naive",
) -> pd.DataFrame:
    """Wide table of ``metric`` per segment (rows) and model (columns).

    Includes ``best_model`` per segment and each model's improvement over ``reference`` (%),
    sorted by segment volume.
    """
    long = segment_errors(predictions, by, models)
    wide = long.pivot(index=by, columns="model", values=metric)[list(models)]
    volume = long.drop_duplicates(by).set_index(by)["volume_share"]
    wide["best_model"] = wide[list(models)].idxmin(axis=1)
    for model in models:
        if model != reference:
            wide[f"{model}_vs_{reference}_%"] = 100 * (1 - wide[model] / wide[reference])
    wide["volume_share"] = volume
    return wide.sort_values("volume_share", ascending=False)


def all_segment_tables(
    predictions: pd.DataFrame, metric: str = "WAPE", models: tuple[str, ...] = DEFAULT_MODELS
) -> dict[str, pd.DataFrame]:
    """``compare_segments`` for every dimension in ``SEGMENTS``."""
    return {by: compare_segments(predictions, by, metric, models) for by in SEGMENTS}
