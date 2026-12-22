"""Friendly messages for the two things that can leave a page without data."""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd
import streamlit as st

from components.data import ArtifactMissingError
from components.i18n import t


def run_page(page: Callable[[], None]) -> None:
    """Run a page and explain a missing data file instead of showing a traceback."""
    try:
        page()
    except ArtifactMissingError as error:
        st.error(t("error.missing_artifact"))
        st.caption(str(error))


def require_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Stop the page with a hint when the filters leave no rows."""
    if df.empty:
        st.info(t("error.no_rows"))
        st.stop()
    return df
