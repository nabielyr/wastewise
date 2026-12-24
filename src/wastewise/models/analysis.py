"""Error analysis of holdout forecasts: by segment, by demand volume, and model explanations.

Input is the holdout prediction table from ``wastewise.models.predict`` (one ``fc_<model>``
column per model). Every function returns a tidy DataFrame for notebooks and the dashboard.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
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


VOLUME_LABELS = ("low", "mid-low", "mid-high", "high")


def add_volume_segment(
    predictions: pd.DataFrame,
    history: pd.DataFrame,
    labels: tuple[str, ...] = VOLUME_LABELS,
) -> pd.DataFrame:
    """Add ``volume``: quantile bucket of each series' mean weekly orders in ``history``.

    ``history`` should only contain weeks before the forecast window (known at forecast time).
    Series without history get the label "new".
    """
    keys = ["center_id", "meal_id"]
    level = history.groupby(keys, observed=True)[TARGET_COL].mean().rename("history_mean")
    buckets = pd.qcut(level, len(labels), labels=list(labels))
    out = predictions.merge(
        pd.DataFrame({"history_mean": level, "volume": buckets}).reset_index(), on=keys, how="left"
    )
    out["volume"] = out["volume"].cat.add_categories(["new"]).fillna("new")
    return out


def volume_errors(
    predictions: pd.DataFrame,
    history: pd.DataFrame,
    models: tuple[str, ...] = DEFAULT_MODELS,
) -> pd.DataFrame:
    """WAPE and bias_pct per volume bucket and model, plus each bucket's volume share."""
    segmented = add_volume_segment(predictions, history)
    long = segment_errors(segmented, "volume", models)
    wide = pd.concat(
        [
            long.pivot(index="volume", columns="model", values=metric).add_suffix(f"_{metric}")
            for metric in ("WAPE", "bias_pct")
        ],
        axis=1,
    )
    shares = long.drop_duplicates("volume").set_index("volume")[["rows", "volume_share"]]
    order = [label for label in (*VOLUME_LABELS, "new") if label in wide.index]
    return wide.join(shares).loc[order]


def feature_importance(model: lgb.Booster) -> pd.DataFrame:
    """LightGBM gain and split importance per feature, with gain share and cumulative share."""
    table = pd.DataFrame(
        {
            "feature": model.feature_name(),
            "gain": model.feature_importance(importance_type="gain"),
            "splits": model.feature_importance(importance_type="split"),
        }
    ).sort_values("gain", ascending=False)
    table["gain_share"] = table["gain"] / table["gain"].sum()
    table["cumulative_share"] = table["gain_share"].cumsum()
    return table.reset_index(drop=True)


FEATURE_GROUPS = {
    "own lags": ("orders_lag", "weeks_since"),
    "own rolling stats": ("orders_roll",),
    "network aggregates": ("meal_mean", "center_mean", "category_mean"),
    "price and discount": ("checkout_price", "base_price", "discount", "price_"),
    "promotion": ("emailer", "homepage", "promo_"),
    "identity and location": ("_cat", "center_type", "category", "cuisine", "op_area"),
    "time": ("week_", "trend", "series_"),
}


def importance_by_group(importance: pd.DataFrame) -> pd.Series:
    """Sum of gain share per feature group (first matching group wins)."""

    def group_of(name: str) -> str:
        for group, patterns in FEATURE_GROUPS.items():
            if any(p in name for p in patterns):
                return group
        return "other"

    groups = importance["feature"].map(group_of)
    return importance.groupby(groups)["gain_share"].sum().sort_values(ascending=False)


def shap_values(
    model: lgb.Booster, df: pd.DataFrame, sample: int | None = 5000, seed: int = 42
) -> tuple[pd.DataFrame, float, pd.DataFrame]:
    """Exact TreeSHAP contributions from LightGBM (``pred_contrib``), on the log1p scale.

    Returns (contributions DataFrame with one column per feature, base value, sampled rows).
    For every row, base value + sum of contributions = the model's log1p prediction.
    """
    rows = df.sample(min(sample, len(df)), random_state=seed) if sample else df
    features = model.feature_name()
    raw = np.asarray(model.predict(rows[features], pred_contrib=True))
    contrib = pd.DataFrame(raw[:, :-1], columns=features, index=rows.index)
    base_value = float(raw[0, -1])
    return contrib, base_value, rows


def shap_summary(contrib: pd.DataFrame) -> pd.DataFrame:
    """Mean |SHAP| per feature (log1p scale), with share of the total, sorted descending."""
    mean_abs = contrib.abs().mean().sort_values(ascending=False)
    return pd.DataFrame({"mean_abs_shap": mean_abs, "share": mean_abs / mean_abs.sum()})


def explain_row(
    contrib: pd.DataFrame, rows: pd.DataFrame, base_value: float, index: int, top: int = 6
) -> pd.DataFrame:
    """Top contributions for one row, with the feature value and the effect as a multiplier.

    On the log1p scale contributions add up; ``multiplier`` = exp(contribution) shows roughly
    how much each feature scales the forecast (e.g. 1.30 = about +30%).
    """
    row = pd.Series(contrib.loc[index])
    order = row.abs().sort_values(ascending=False).index[:top]
    table = pd.DataFrame(
        {
            "value": [rows.loc[index, f] for f in order],
            "shap_log": row[order].to_numpy(),
        },
        index=order,
    )
    table["multiplier"] = np.exp(table["shap_log"])
    table.attrs["prediction"] = float(np.expm1(base_value + row.sum()))
    table.attrs["baseline"] = float(np.expm1(base_value))
    return table
