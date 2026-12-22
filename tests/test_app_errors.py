"""Tests for empty selections, missing data files and unreachable service levels."""

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))


def test_missing_artifact_shows_message_instead_of_traceback():
    def script():
        from pathlib import Path

        from components.data import artifact_path
        from components.errors import run_page

        run_page(lambda: artifact_path("missing.csv", Path("nowhere")))

    at = AppTest.from_function(script).run()
    assert not at.exception
    assert "make app-data" in at.error[0].value


def test_empty_selection_stops_the_page_with_a_hint():
    def script():
        import pandas as pd
        import streamlit as st
        from components.errors import require_rows

        require_rows(pd.DataFrame({"week": []}))
        st.title("not reached")

    at = AppTest.from_function(script).run()
    assert not at.exception
    assert len(at.info) == 1
    assert not at.title


def test_simulator_survives_unreachable_service_level(monkeypatch):
    from wastewise.simulation import optimize

    def unreachable(*args, **kwargs):
        raise ValueError("not reachable")

    monkeypatch.setattr(optimize, "buffer_for_target", unreachable)
    at = AppTest.from_file(str(APP_DIR / "pages" / "simulator.py"), default_timeout=60).run()
    assert not at.exception
    assert len(at.warning) == 1
