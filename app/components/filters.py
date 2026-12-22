"""Filter row shared by the pages: each filter only offers values that are still possible."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.errors import require_rows
from components.i18n import t


def apply_filters(df: pd.DataFrame, selections: dict[str, list]) -> pd.DataFrame:
    """Keep rows matching every non-empty selection (an empty selection means everything)."""
    for column, values in selections.items():
        if values:
            df = df[df[column].isin(values)]
    return df


def filter_row(df: pd.DataFrame, columns: list[str], key: str) -> pd.DataFrame:
    """Render one multiselect per column, left to right, and return the filtered rows.

    The page stops with a hint when nothing matches.
    """
    selections: dict[str, list] = {}
    for slot, column in zip(st.columns(len(columns)), columns, strict=True):
        options = sorted(apply_filters(df, selections)[column].unique().tolist())
        selections[column] = slot.multiselect(
            t(f"filter.{column}"), options, key=f"{key}_{column}", placeholder=t("filter.all")
        )
    return require_rows(apply_filters(df, selections))
