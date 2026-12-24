"""Export lightweight, committed artifacts for the Streamlit dashboard into data/app/.

The dashboard never reads raw or processed data; everything it shows comes from these files,
which are small enough to commit (the total is checked against ``MAX_TOTAL_MB``).

Usage:
    python -m wastewise.export
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import pandas as pd

from wastewise.config import APP_DATA_DIR, PROCESSED_DATA_DIR, REPORTS_DIR, TARGET_COL
from wastewise.utils.log import setup_logging

logger = logging.getLogger(__name__)

MAX_TOTAL_MB = 50.0

DEMAND_COLS = [
    "week",
    "center_id",
    "meal_id",
    "category",
    "cuisine",
    "center_type",
    "region_code",
    "checkout_price",
    "base_price",
    "emailer_for_promotion",
    "homepage_featured",
    TARGET_COL,
]
REPORT_FILES = [
    "baseline_results.csv",
    "model_comparison.csv",
    "bias_correction.csv",
    "errors_by_category.csv",
    "errors_by_volume.csv",
    "feature_importance.csv",
    "shap_summary.csv",
    "sim_policies_buffer0.csv",
    "sim_policies_equal_service_95.csv",
    "sim_policies_validation_tuned_95.csv",
    "sim_policies_rolling_95.csv",
    "sim_rolling_buffers.csv",
    "sim_tradeoff_curve.csv",
    "cv_model_comparison.csv",
    "best_params.json",
]


def dir_size_mb(path: Path) -> float:
    """Total size of all files under ``path`` in megabytes."""
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e6


def build_summary(
    model_comparison: pd.DataFrame, equal_service: pd.DataFrame, rolling: pd.DataFrame
) -> dict:
    """Headline numbers for the Overview page, computed from the saved result tables."""
    holdout = model_comparison[model_comparison["split"] == "holdout"].set_index("model")
    wape = holdout["WAPE"].astype(float).to_dict()
    eq = equal_service.set_index("policy")
    roll = rolling.set_index("policy")
    return {
        "holdout_weeks": "136-145",
        "wape": wape,
        "rmsle": holdout["RMSLE"].astype(float).to_dict(),
        "wape_improvement_vs_naive": {
            model: 1 - wape[model] / wape["naive"] for model in ("lgbm", "ridge")
        },
        "equal_service_fill_rate": eq["fill_rate"].astype(float).to_dict()["naive"],
        # 0.0 - x avoids printing "-0.0" for the reference policy
        "waste_cut_vs_naive": (0.0 - eq["waste_change_%"] / 100).to_dict(),
        "waste_cut_vs_naive_rolling": (0.0 - roll["waste_change_%"] / 100).to_dict(),
        "fill_rate_rolling": roll["fill_rate"].astype(float).to_dict(),
        "waste_portions": eq["waste"].astype(float).to_dict(),
        "waste_cost": eq["waste_cost"].astype(float).to_dict(),
        "buffer": eq["buffer"].astype(float).to_dict(),
    }


def export_app_artifacts(
    processed_dir: Path = PROCESSED_DATA_DIR,
    reports_dir: Path = REPORTS_DIR,
    app_dir: Path = APP_DATA_DIR,
) -> dict[str, float]:
    """Write dashboard artifacts and return their sizes in MB. Raises if the total is too big."""
    from wastewise.data.clean import load_clean

    app_dir = Path(app_dir)
    app_dir.mkdir(parents=True, exist_ok=True)

    demand = load_clean(processed_dir)[DEMAND_COLS]
    demand.to_parquet(app_dir / "demand.parquet", index=False, compression="zstd")
    for name in ("holdout_predictions.parquet", "validation_predictions.parquet"):
        pd.read_parquet(Path(processed_dir) / name).to_parquet(
            app_dir / name, index=False, compression="zstd"
        )
    for name in REPORT_FILES:
        shutil.copyfile(Path(reports_dir) / name, app_dir / name)

    summary = build_summary(
        pd.read_csv(Path(reports_dir) / "model_comparison.csv"),
        pd.read_csv(Path(reports_dir) / "sim_policies_equal_service_95.csv"),
        pd.read_csv(Path(reports_dir) / "sim_policies_rolling_95.csv"),
    )
    (app_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    sizes = {f.name: f.stat().st_size / 1e6 for f in sorted(app_dir.iterdir()) if f.is_file()}
    total = sum(sizes.values())
    if total > MAX_TOTAL_MB:
        raise RuntimeError(f"app artifacts are {total:.1f} MB, above the {MAX_TOTAL_MB} MB limit")
    return sizes


def main() -> None:
    setup_logging()
    sizes = export_app_artifacts()
    for name, mb in sizes.items():
        logger.info("%-45s %7.2f MB", name, mb)
    logger.info("%-45s %7.2f MB (limit %.0f MB)", "total", sum(sizes.values()), MAX_TOTAL_MB)


if __name__ == "__main__":
    main()
