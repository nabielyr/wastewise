"""Export lightweight, committed artifacts for the Streamlit dashboard into data/app/.

The dashboard never reads raw or processed data; everything it shows comes from these files,
which are small enough to commit (the total is checked against ``MAX_TOTAL_MB``).

Usage:
    python -m wastewise.export
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from wastewise.config import APP_DATA_DIR, PROCESSED_DATA_DIR, REPORTS_DIR, TARGET_COL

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
    naive, lgbm, ridge = (holdout.loc[m] for m in ("naive", "lgbm", "ridge"))
    eq = equal_service.set_index("policy")
    roll = rolling.set_index("policy")
    return {
        "holdout_weeks": "136-145",
        "wape": {m: float(holdout.loc[m, "WAPE"]) for m in holdout.index},
        "rmsle": {m: float(holdout.loc[m, "RMSLE"]) for m in holdout.index},
        "wape_improvement_vs_naive": {
            "lgbm": float(1 - lgbm["WAPE"] / naive["WAPE"]),
            "ridge": float(1 - ridge["WAPE"] / naive["WAPE"]),
        },
        "equal_service_fill_rate": float(eq.loc["naive", "fill_rate"]),
        "waste_cut_vs_naive": {
            policy: float(0.0 - eq.loc[policy, "waste_change_%"] / 100) for policy in eq.index
        },
        "waste_cut_vs_naive_rolling": {
            policy: float(0.0 - roll.loc[policy, "waste_change_%"] / 100) for policy in roll.index
        },
        "fill_rate_rolling": roll["fill_rate"].astype(float).to_dict(),
        "waste_portions": {policy: float(eq.loc[policy, "waste"]) for policy in eq.index},
        "waste_cost": {policy: float(eq.loc[policy, "waste_cost"]) for policy in eq.index},
        "buffer": {policy: float(eq.loc[policy, "buffer"]) for policy in eq.index},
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
    sizes = export_app_artifacts()
    for name, mb in sizes.items():
        print(f"{name:<45} {mb:7.2f} MB")
    print(f"{'total':<45} {sum(sizes.values()):7.2f} MB (limit {MAX_TOTAL_MB:.0f} MB)")


if __name__ == "__main__":
    main()
