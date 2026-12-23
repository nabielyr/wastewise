"""Smoke tests for the Streamlit app (headless, using Streamlit's AppTest)."""

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

PAGES = sorted((APP_DIR / "views").glob("*.py"))


def run_page(path: Path, lang: str = "id") -> AppTest:
    at = AppTest.from_file(str(path), default_timeout=60)
    at.session_state["lang"] = lang
    return at.run()


def test_home_renders_without_errors():
    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "WasteWise"


def test_language_toggle_switches_text():
    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=60).run()
    assert "Halaman" in [h.value for h in at.subheader]
    at.sidebar.radio[0].set_value("en").run()
    assert not at.exception
    assert "Pages" in [h.value for h in at.subheader]


@pytest.mark.parametrize("lang", ["id", "en"])
@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_every_page_renders_in_both_languages(page, lang):
    at = run_page(page, lang)
    assert not at.exception, at.exception[0].value
    assert at.title


def test_no_pages_folder_next_to_the_entry_point():
    """A ``pages`` folder makes direct links skip Home.py (no language toggle or translations)."""
    assert not (APP_DIR / "pages").exists()
