"""Tests for dashboard artifact export helpers."""

import pandas as pd
import pytest

from wastewise.export import build_summary, dir_size_mb


def test_build_summary_from_result_tables():
    comparison = pd.DataFrame(
        {
            "split": ["holdout"] * 3 + ["validation"],
            "model": ["naive", "ridge", "lgbm", "naive"],
            "WAPE": [0.4, 0.3, 0.2, 0.9],
            "RMSLE": [0.7, 0.5, 0.4, 0.9],
        }
    )
    equal_service = pd.DataFrame(
        {
            "policy": ["naive", "lightgbm"],
            "fill_rate": [0.95, 0.95],
            "waste": [1000.0, 400.0],
            "waste_cost": [50.0, 20.0],
            "buffer": [0.7, 0.4],
            "waste_change_%": [0.0, -60.0],
        }
    )
    rolling = equal_service.assign(**{"waste_change_%": [0.0, -70.0]})
    summary = build_summary(comparison, equal_service, rolling)
    assert summary["waste_cut_vs_naive_rolling"]["lightgbm"] == pytest.approx(0.7)
    assert summary["wape"]["lgbm"] == 0.2
    assert summary["wape_improvement_vs_naive"]["lgbm"] == pytest.approx(0.5)
    assert summary["waste_cut_vs_naive"]["lightgbm"] == pytest.approx(0.6)
    assert summary["equal_service_fill_rate"] == 0.95


def test_dir_size_mb(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"x" * 500_000)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.bin").write_bytes(b"x" * 250_000)
    assert dir_size_mb(tmp_path) == pytest.approx(0.75)
