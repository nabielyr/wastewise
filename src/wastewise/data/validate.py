"""Schema and sanity validation for the cleaned dataset.

Validation never changes data: it returns a list of human-readable problems, and ``validate``
raises ``DataValidationError`` when there are any. Run it on every dataset a pipeline stage writes.
"""

from __future__ import annotations

import pandas as pd
from pandas.api import types as ptypes

from wastewise.config import SERIES_KEYS, TARGET_COL, TIME_COL

# Required columns and the kind of dtype each must have
SCHEMA: dict[str, str] = {
    "week": "integer",
    "center_id": "integer",
    "meal_id": "integer",
    "checkout_price": "float",
    "base_price": "float",
    "emailer_for_promotion": "integer",
    "homepage_featured": "integer",
    "num_orders": "integer",
    "city_code": "integer",
    "region_code": "integer",
    "center_type": "category",
    "op_area": "float",
    "category": "category",
    "cuisine": "category",
}

_KIND_CHECKS = {
    "integer": ptypes.is_integer_dtype,
    "float": ptypes.is_float_dtype,
    "category": lambda dtype: isinstance(dtype, pd.CategoricalDtype),
}


class DataValidationError(ValueError):
    """Raised when a dataset breaks the schema or a sanity rule."""


def check_schema(df: pd.DataFrame, schema: dict[str, str] = SCHEMA) -> list[str]:
    """Return problems with missing columns or wrong dtype kinds."""
    problems = []
    for col, kind in schema.items():
        if col not in df.columns:
            problems.append(f"missing column '{col}'")
        elif not _KIND_CHECKS[kind](df[col].dtype):
            problems.append(f"column '{col}' should be {kind}, got {df[col].dtype}")
    return problems


def check_rules(df: pd.DataFrame) -> list[str]:
    """Return problems with values: ranges, flags, nulls, duplicate keys and week order."""
    problems = []

    def count(mask: pd.Series, message: str) -> None:
        n = int(mask.sum())
        if n:
            problems.append(f"{n} row(s): {message}")

    present = [c for c in SCHEMA if c in df.columns]
    count(df[present].isna().any(axis=1), "missing values in required columns")
    if TARGET_COL in df:
        count(df[TARGET_COL] < 0, f"{TARGET_COL} < 0")
    for col in ("checkout_price", "base_price", "op_area"):
        if col in df:
            count(df[col] <= 0, f"{col} <= 0")
    for col in ("emailer_for_promotion", "homepage_featured"):
        if col in df:
            count(~df[col].isin([0, 1]), f"{col} not in {{0, 1}}")

    keys = [TIME_COL, *SERIES_KEYS]
    if all(k in df for k in keys):
        count(df.duplicated(keys), "duplicated (week, center_id, meal_id) key")

        weeks = pd.Series(sorted(df[TIME_COL].dropna().unique()))
        if len(weeks) and (weeks.diff().dropna() != 1).any():
            missing = sorted(set(range(int(weeks.min()), int(weeks.max()) + 1)) - set(weeks))
            problems.append(f"weeks are not consecutive, missing weeks: {missing[:10]}")

        unsorted = df.groupby(list(SERIES_KEYS), observed=True)[TIME_COL].apply(
            lambda s: not s.is_monotonic_increasing
        )
        if unsorted.any():
            problems.append(f"{int(unsorted.sum())} series not sorted by week")
    return problems


def find_problems(df: pd.DataFrame) -> list[str]:
    """Return all schema and rule problems (empty list means the data is valid)."""
    schema_problems = check_schema(df)
    return schema_problems + check_rules(df)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Raise DataValidationError listing every problem, or return ``df`` unchanged if valid."""
    problems = find_problems(df)
    if problems:
        raise DataValidationError("Data validation failed:\n- " + "\n- ".join(problems))
    return df
