"""The result tables in README.md and docs/methodology.md must match the files in reports/."""

from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def table_rows(file: str) -> dict[tuple[str, int], list[str]]:
    """Markdown table rows by (first cell, number of cells), without bold markers."""
    rows = {}
    for line in (ROOT / file).read_text(encoding="utf-8").splitlines():
        if line.startswith("|"):
            cells = [cell.strip().strip("*") for cell in line.strip("|").split("|")]
            rows[(cells[0], len(cells))] = cells[1:]
    return rows


def percent(value: float, signed: bool = False, digits: int = 1) -> str:
    return f"{100 * value:{'+' if signed else ''}.{digits}f}%"


@pytest.fixture(scope="module")
def policies():
    return pd.read_csv(REPORTS / "sim_policies_equal_service_95.csv").set_index("policy")


def test_methodology_accuracy_table():
    rows = table_rows("docs/methodology.md")
    scores = pd.read_csv(REPORTS / "model_comparison.csv").query("split == 'holdout'")
    for _, r in scores.iterrows():
        expected = [f"{r.WAPE:.3f}", f"{r.MAE:.1f}", f"{r.RMSE:.1f}", f"{r.RMSLE:.3f}"]
        documented = rows[(r.model.replace("_", " "), 6)]
        assert documented == [*expected, percent(r.bias_pct, signed=True)], r.model


def test_methodology_policy_table(policies):
    rows = table_rows("docs/methodology.md")
    for name, r in policies.iterrows():
        assert rows[(name, 5)] == [
            percent(r.buffer, signed=True),
            percent(r.fill_rate),
            percent(r.waste_rate),
            f"{r['waste_change_%']:.1f}%",
        ], name


def test_methodology_buffer_table(policies):
    rows = table_rows("docs/methodology.md")
    files = {
        "The holdout (equal service)": policies,
        "The previous 10 weeks, every week": "sim_policies_rolling_95.csv",
        "Validation weeks 126-135, once": "sim_policies_validation_tuned_95.csv",
    }
    for label, source in files.items():
        table = source if label.startswith("The holdout") else pd.read_csv(REPORTS / source)
        table = table.reset_index().set_index("policy")
        assert rows[(label, 4)] == [
            percent(table.loc["naive", "fill_rate"]),
            percent(table.loc["lightgbm", "fill_rate"]),
            f"{table.loc['lightgbm', 'waste_change_%']:.1f}%",
        ], label


def test_readme_tables(policies):
    rows = table_rows("README.md")
    holdout = pd.read_csv(REPORTS / "model_comparison.csv").query("split == 'holdout'")
    holdout = holdout.set_index("model")["WAPE"]
    cv = pd.read_csv(REPORTS / "cv_model_comparison.csv").groupby("model")["WAPE"].mean()
    names = {
        "Last week's orders": ("naive", "naive"),
        "4-week average": (None, "moving average (4w)"),
        "Ridge regression": ("ridge", "ridge"),
        "LightGBM": ("lgbm", "lightgbm"),
    }
    accuracy = (ROOT / "README.md").read_text(encoding="utf-8").split("**2.")[0]
    for label, (model, policy) in names.items():
        if model:
            row = f"| {percent(holdout[model])} | {percent(cv[model])} |"
            assert row in accuracy.replace("*", ""), label
        change = policies.loc[policy, "waste_change_%"]
        documented = rows[(label, 3)]
        assert documented[0] == percent(policies.loc[policy, "buffer"], signed=True, digits=0)
        assert documented[1] == (f"{change:.1f}%" if policy != "naive" else ""), label
