"""Smoke tests for the Streamlit app (headless, using Streamlit's AppTest)."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parents[1] / "app"


def run_page(path: Path) -> AppTest:
    at = AppTest.from_file(str(path), default_timeout=60)
    return at.run()


def test_home_renders_without_errors():
    at = run_page(APP_DIR / "Home.py")
    assert not at.exception
    assert at.title[0].value == "WasteWise"
