"""Make the ``wastewise`` package importable when the app runs from a plain checkout."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def ensure_src_on_path() -> None:
    """Add ``src/`` to ``sys.path`` if the package is not installed (e.g. Streamlit Cloud)."""
    src = str(ROOT / "src")
    try:
        import wastewise  # noqa: F401
    except ImportError:
        if src not in sys.path:
            sys.path.insert(0, src)
