"""Cached loaders for the dashboard artifacts in data/app/ (written by ``make app-data``).

Pages call these instead of reading files directly, so every file is read once per session
and the app never touches raw or processed data.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "app"
PREDICTION_SPLITS = {
    "holdout": "holdout_predictions.parquet",
    "validation": "validation_predictions.parquet",
}


class ArtifactMissingError(FileNotFoundError):
    """Raised when a dashboard artifact has not been exported yet."""


def artifact_path(name: str, data_dir: Path = APP_DATA_DIR) -> Path:
    path = Path(data_dir) / name
    if not path.is_file():
        raise ArtifactMissingError(f"{path.name} not found in {data_dir}. Run `make app-data`.")
    return path


@st.cache_data(show_spinner=False)
def load_summary(data_dir: Path = APP_DATA_DIR) -> dict:
    """Headline numbers (summary.json)."""
    return json.loads(artifact_path("summary.json", data_dir).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_demand(data_dir: Path = APP_DATA_DIR) -> pd.DataFrame:
    """Weekly orders per center and meal with price, promotion and location columns."""
    return pd.read_parquet(artifact_path("demand.parquet", data_dir))


@st.cache_data(show_spinner=False)
def load_predictions(split: str = "holdout", data_dir: Path = APP_DATA_DIR) -> pd.DataFrame:
    """Forecasts of every model for the holdout or validation weeks."""
    if split not in PREDICTION_SPLITS:
        raise ValueError(f"split must be one of {list(PREDICTION_SPLITS)}")
    return pd.read_parquet(artifact_path(PREDICTION_SPLITS[split], data_dir))


@st.cache_data(show_spinner=False)
def load_report(name: str, data_dir: Path = APP_DATA_DIR) -> pd.DataFrame:
    """A result table exported from reports/ (e.g. "model_comparison.csv")."""
    return pd.read_csv(artifact_path(name, data_dir))
