"""Time-based train / validation / holdout split (docs/decisions.md D-007).

Splits are made on week numbers, never on rows, so no future week leaks into training.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from wastewise.config import HOLDOUT_WEEKS, TIME_COL, VALIDATION_WEEKS


@dataclass(frozen=True)
class SplitWeeks:
    """Inclusive week ranges of each split."""

    train: tuple[int, int]
    validation: tuple[int, int]
    holdout: tuple[int, int]

    def describe(self) -> str:
        return (
            f"train weeks {self.train[0]}-{self.train[1]}, "
            f"validation weeks {self.validation[0]}-{self.validation[1]}, "
            f"holdout weeks {self.holdout[0]}-{self.holdout[1]}"
        )


def split_weeks(
    first_week: int,
    last_week: int,
    validation_weeks: int = VALIDATION_WEEKS,
    holdout_weeks: int = HOLDOUT_WEEKS,
) -> SplitWeeks:
    """Compute week ranges: holdout = last ``holdout_weeks``, validation = the block before it."""
    holdout_start = last_week - holdout_weeks + 1
    validation_start = holdout_start - validation_weeks
    if validation_start <= first_week:
        raise ValueError(
            f"not enough weeks ({first_week}-{last_week}) for {validation_weeks} validation "
            f"and {holdout_weeks} holdout weeks"
        )
    return SplitWeeks(
        train=(first_week, validation_start - 1),
        validation=(validation_start, holdout_start - 1),
        holdout=(holdout_start, last_week),
    )


def time_split(
    df: pd.DataFrame,
    validation_weeks: int = VALIDATION_WEEKS,
    holdout_weeks: int = HOLDOUT_WEEKS,
) -> tuple[dict[str, pd.DataFrame], SplitWeeks]:
    """Split ``df`` into train, validation and holdout frames by week number."""
    weeks = split_weeks(
        int(df[TIME_COL].min()), int(df[TIME_COL].max()), validation_weeks, holdout_weeks
    )
    parts = {
        name: df[df[TIME_COL].between(*bounds)]
        for name, bounds in (
            ("train", weeks.train),
            ("validation", weeks.validation),
            ("holdout", weeks.holdout),
        )
    }
    return parts, weeks


# (first, last) week of training, (first, last) week of validation
Fold = tuple[tuple[int, int], tuple[int, int]]


def expanding_folds(
    last_week: int, n_folds: int = 4, fold_weeks: int = 10, min_train_weeks: int = 52
) -> list[Fold]:
    """Expanding-window folds ending at ``last_week``: [((train_lo, train_hi), (val_lo, val_hi))].

    Each fold validates on ``fold_weeks`` consecutive weeks and trains on every week before them.
    Folds are ordered from oldest to newest. Use ``last_week`` = end of the validation window so
    the holdout is never touched.
    """
    folds = []
    for i in range(n_folds, 0, -1):
        val_hi = last_week - (i - 1) * fold_weeks
        val_lo = val_hi - fold_weeks + 1
        if val_lo - 1 < min_train_weeks:
            raise ValueError(f"fold {val_lo}-{val_hi} leaves fewer than {min_train_weeks} weeks")
        folds.append(((1, val_lo - 1), (val_lo, val_hi)))
    return folds
