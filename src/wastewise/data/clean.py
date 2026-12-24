"""Cleaning rules for the merged train set, based on the EDA findings (notebooks/01_eda.ipynb).

The raw data turned out to be clean (no nulls, duplicates or impossible values), so cleaning
is mostly defensive: it enforces the rules, records what it changed, and flags suspicious prices
instead of deleting them. Missing weeks are deliberately NOT filled with zeros (see
docs/decisions.md D-006).

Running this module builds data/processed/clean.parquet from data/interim/:
    python -m wastewise.data.clean
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from wastewise.config import (
    CLEAN_FILE,
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
    SERIES_KEYS,
    TARGET_COL,
    TIME_COL,
)
from wastewise.data.load import load_interim_merged
from wastewise.data.validate import validate
from wastewise.utils.log import setup_logging

logger = logging.getLogger(__name__)

KEY_COLS = [TIME_COL, *SERIES_KEYS]
DROP_COLS = ["id"]

# checkout_price / base_price below this is a likely price error (4 rows in the real data)
MIN_PRICE_RATIO = 0.2


@dataclass
class CleaningReport:
    """Counts of what each cleaning rule did, for logging and tests."""

    rows_in: int = 0
    rows_out: int = 0
    dropped: dict[str, int] = field(default_factory=dict)
    price_anomalies: int = 0

    def summary(self) -> str:
        dropped = ", ".join(f"{k}={v}" for k, v in self.dropped.items()) or "none"
        return (
            f"rows in={self.rows_in:,}, rows out={self.rows_out:,}, dropped: {dropped}, "
            f"price anomalies flagged={self.price_anomalies:,}"
        )


def drop_invalid_rows(df: pd.DataFrame, report: CleaningReport | None = None) -> pd.DataFrame:
    """Drop rows that break basic validity rules and record how many each rule removed.

    Rules: missing values in key, price or target columns; non-positive prices or orders; promotion
    flags outside {0, 1}; duplicated (week, center_id, meal_id) keys (the last occurrence is kept).
    """
    report = report if report is not None else CleaningReport()
    required = [*KEY_COLS, "checkout_price", "base_price", TARGET_COL]
    rules = {
        "missing_required": df[required].isna().any(axis=1),
        "non_positive_price": (df["checkout_price"] <= 0) | (df["base_price"] <= 0),
        "non_positive_orders": df[TARGET_COL] <= 0,
        "invalid_promo_flag": ~df[["emailer_for_promotion", "homepage_featured"]]
        .isin([0, 1])
        .all(axis=1),
    }
    bad = pd.Series(False, index=df.index)
    for name, mask in rules.items():
        report.dropped[name] = int((mask & ~bad).sum())
        bad |= mask
    out = df.loc[~bad]

    duplicated = out.duplicated(KEY_COLS, keep="last")
    report.dropped["duplicate_key"] = int(duplicated.sum())
    return out.loc[~duplicated]


def flag_price_anomalies(df: pd.DataFrame, min_ratio: float = MIN_PRICE_RATIO) -> pd.DataFrame:
    """Add a boolean ``price_anomaly`` column for implausibly deep discounts."""
    ratio = df["checkout_price"] / df["base_price"]
    return df.assign(price_anomaly=ratio < min_ratio)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Run all cleaning rules on the merged train set and return the result plus a report.

    Output is sorted by series and week, has a fresh index, no ``id`` column and a
    ``price_anomaly`` flag. Extreme order values are kept on purpose: they are real demand spikes.
    """
    report = CleaningReport(rows_in=len(df))
    out = drop_invalid_rows(df, report)
    out = out.drop(columns=[c for c in DROP_COLS if c in out.columns])
    out = flag_price_anomalies(out)
    out = out.sort_values([*SERIES_KEYS, TIME_COL]).reset_index(drop=True)

    report.rows_out = len(out)
    report.price_anomalies = int(out["price_anomaly"].sum())
    return out, report


def build_clean_dataset(
    interim_dir: Path = INTERIM_DATA_DIR, processed_dir: Path = PROCESSED_DATA_DIR
) -> Path:
    """Clean and validate the interim merged data, then write it to ``processed_dir``."""
    cleaned, report = clean(load_interim_merged(interim_dir))
    validate(cleaned)
    out_path = Path(processed_dir) / CLEAN_FILE
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_parquet(out_path, index=False)
    logger.info("Cleaning: %s", report.summary())
    logger.info("Wrote validated clean dataset to %s", out_path)
    return out_path


def load_clean(processed_dir: Path = PROCESSED_DATA_DIR) -> pd.DataFrame:
    """Read the clean dataset written by ``build_clean_dataset``."""
    path = Path(processed_dir) / CLEAN_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run `make clean-data` first.")
    return pd.read_parquet(path)


if __name__ == "__main__":
    setup_logging()
    build_clean_dataset()
