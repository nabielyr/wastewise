"""requirements.txt (used for the online dashboard) must fit the app and pyproject.toml."""

import subprocess
import sys
import tomllib
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]

# Imports every module the dashboard uses and prints the third-party packages that got loaded
LIST_IMPORTS = """
import re, sys
from pathlib import Path
sys.path[:0] = ["src", "app"]
for path in Path("app").rglob("*.py"):
    for line in path.read_text(encoding="utf-8").splitlines():
        if match := re.match(r"(?:from|import) (wastewise[\\w.]*)", line):
            __import__(match[1])
heavy = {"lightgbm", "sklearn", "shap", "statsmodels", "matplotlib", "seaborn", "kaggle"}
print(sorted(heavy & set(sys.modules)))
"""


def requirements() -> dict[str, Requirement]:
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    parsed = [Requirement(line) for line in lines if line and not line.startswith("#")]
    return {requirement.name: requirement for requirement in parsed}


def test_versions_satisfy_pyproject():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    allowed = {r.name: r for r in map(Requirement, project["dependencies"])}
    for name, requirement in requirements().items():
        assert name in allowed, f"{name} is not a dependency in pyproject.toml"
        pinned = [spec.version for spec in requirement.specifier if spec.operator == "=="]
        assert all(allowed[name].specifier.contains(version) for version in pinned), name


def test_dashboard_does_not_need_the_modeling_packages():
    result = subprocess.run(
        [sys.executable, "-c", LIST_IMPORTS], cwd=ROOT, capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"
