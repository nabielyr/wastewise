"""Tests for the full feature pipeline on the fixture data."""

from pathlib import Path

import pandas as pd
import pytest

from wastewise.data.clean import build_clean_dataset
from wastewise.data.load import save_merged_train
from wastewise.features.build import (
    build_features_dataset,
    categorical_feature_names,
    feature_columns,
    load_features,
)

FIXTURE_RAW = Path(__file__).parent / "fixtures" / "raw"


@pytest.fixture
def features(tmp_path):
    save_merged_train(FIXTURE_RAW, tmp_path / "interim")
    build_clean_dataset(tmp_path / "interim", tmp_path)
    build_features_dataset(tmp_path)
    return load_features(tmp_path)


def test_features_keep_all_rows_and_target(features):
    assert len(features) == 6
    assert features["num_orders"].notna().all()


def test_feature_columns_exist_and_exclude_target(features):
    cols = feature_columns(features)
    assert "num_orders" not in cols
    assert len(cols) == len(set(cols))
    missing = [c for c in cols if c not in features.columns]
    assert missing == []


def test_categorical_features_survive_parquet(features):
    for col in categorical_feature_names():
        assert isinstance(features[col].dtype, pd.CategoricalDtype)


def test_numeric_features_are_numeric(features):
    cats = set(categorical_feature_names())
    numeric = [c for c in feature_columns(features) if c not in cats]
    assert all(pd.api.types.is_numeric_dtype(features[c]) for c in numeric)


def test_load_features_missing_file_hint(tmp_path):
    with pytest.raises(FileNotFoundError, match="make features"):
        load_features(tmp_path)
