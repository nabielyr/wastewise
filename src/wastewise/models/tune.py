"""Budgeted random search over LightGBM hyperparameters, scored by expanding-window CV.

Candidates are ranked by mean WAPE across folds (the business-facing error), with RMSLE kept for
reference. Only weeks up to the end of validation are used, never the holdout.

Usage:
    python -m wastewise.models.tune [--trials 12]
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd

from wastewise.config import RANDOM_SEED, REPORTS_DIR
from wastewise.models.split import Fold
from wastewise.utils.log import setup_logging

logger = logging.getLogger(__name__)

SEARCH_SPACE: dict[str, list] = {
    "learning_rate": [0.03, 0.05, 0.1],
    "num_leaves": [31, 63, 127, 255],
    "min_data_in_leaf": [20, 50, 100, 200],
    "feature_fraction": [0.6, 0.8, 1.0],
    "lambda_l2": [0.0, 1.0, 5.0],
    "num_boost_round": [200, 400, 600],
}
BEST_PARAMS_FILE = "best_params.json"
TUNING_RESULTS_FILE = "tuning_results.csv"


def load_best_params() -> tuple[dict, int] | None:
    """Return (LightGBM params, num_boost_round) from reports/best_params.json, if it exists."""
    path = REPORTS_DIR / BEST_PARAMS_FILE
    if not path.is_file():
        return None
    best = json.loads(path.read_text(encoding="utf-8"))
    rounds = int(best.pop("num_boost_round"))
    return best, rounds


def sample_candidates(n_trials: int, seed: int = RANDOM_SEED) -> list[dict]:
    """Draw ``n_trials`` distinct random configurations from ``SEARCH_SPACE``."""
    rng = np.random.default_rng(seed)
    seen: set[tuple] = set()
    candidates: list[dict] = []
    max_unique = int(np.prod([len(v) for v in SEARCH_SPACE.values()]))
    while len(candidates) < min(n_trials, max_unique):
        cand = {k: values[rng.integers(len(values))] for k, values in SEARCH_SPACE.items()}
        key = tuple(sorted(cand.items()))
        if key not in seen:
            seen.add(key)
            candidates.append({k: v.item() if hasattr(v, "item") else v for k, v in cand.items()})
    return candidates


def random_search(
    df: pd.DataFrame, folds: list[Fold], n_trials: int = 12, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """Evaluate random candidates with CV; return a results table sorted by mean WAPE."""
    from wastewise.models.train import cross_validate

    rows = []
    for i, cand in enumerate(sample_candidates(n_trials, seed), start=1):
        params = {k: v for k, v in cand.items() if k != "num_boost_round"}
        start = time.time()
        cv = cross_validate(df, folds, params=params, num_boost_round=cand["num_boost_round"])
        rows.append(
            {
                "trial": i,
                **cand,
                "cv_WAPE": cv["WAPE"].mean(),
                "cv_WAPE_std": cv["WAPE"].std(),
                "cv_RMSLE": cv["RMSLE"].mean(),
                "cv_bias_pct": cv["bias_pct"].mean(),
                "seconds": round(time.time() - start, 1),
            }
        )
        logger.info("Trial %d/%d: WAPE=%.4f %s", i, n_trials, rows[-1]["cv_WAPE"], cand)
    return pd.DataFrame(rows).sort_values("cv_WAPE").reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    from wastewise.config import VALIDATION_WEEKS
    from wastewise.features.build import load_features
    from wastewise.models.baselines import add_baseline_forecasts
    from wastewise.models.split import expanding_folds, split_weeks

    parser = argparse.ArgumentParser(description="Random search for LightGBM hyperparameters.")
    parser.add_argument("--trials", type=int, default=12)
    args = parser.parse_args(argv)

    features = load_features()
    weeks = split_weeks(int(features["week"].min()), int(features["week"].max()))
    data = add_baseline_forecasts(features)
    data = data[data["week"] <= weeks.validation[1]]
    folds = expanding_folds(weeks.validation[1], n_folds=4, fold_weeks=VALIDATION_WEEKS)

    results = random_search(data, folds, n_trials=args.trials)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results.round(6).to_csv(REPORTS_DIR / TUNING_RESULTS_FILE, index=False)
    best = results.iloc[0][list(SEARCH_SPACE)].to_dict()
    floats = {"learning_rate", "feature_fraction", "lambda_l2"}
    best = {k: float(v) if k in floats else int(v) for k, v in best.items()}
    (REPORTS_DIR / BEST_PARAMS_FILE).write_text(json.dumps(best, indent=2) + "\n", encoding="utf-8")
    logger.info("Best: %s (CV WAPE %.4f)", best, results.iloc[0]["cv_WAPE"])


if __name__ == "__main__":
    main()
