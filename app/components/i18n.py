"""Minimal bilingual (Indonesian / English) text lookup with a sidebar language toggle.

All UI text lives in ``app/i18n/<lang>.json``. A missing key falls back to English, then to the
key itself, so a forgotten translation is visible instead of crashing the page.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import streamlit as st

I18N_DIR = Path(__file__).resolve().parents[1] / "i18n"
LANGUAGES = {"id": "Bahasa Indonesia", "en": "English"}
DEFAULT_LANGUAGE = "id"
FALLBACK_LANGUAGE = "en"
STATE_KEY = "lang"


@cache
def load_translations(lang: str) -> dict[str, str]:
    """Read the translation file for ``lang``."""
    return json.loads((I18N_DIR / f"{lang}.json").read_text(encoding="utf-8"))


def current_language() -> str:
    return st.session_state.get(STATE_KEY, DEFAULT_LANGUAGE)


def t(key: str, lang: str | None = None, **values) -> str:
    """Translate ``key`` into the current (or given) language; ``values`` fill {placeholders}."""
    lang = lang or current_language()
    text = load_translations(lang).get(key) or load_translations(FALLBACK_LANGUAGE).get(key, key)
    return text.format(**values) if values else text


def language_selector() -> str:
    """Render the language toggle in the sidebar and return the chosen language code."""
    codes = list(LANGUAGES)
    st.sidebar.radio(
        t("sidebar.language"),
        codes,
        format_func=LANGUAGES.get,
        key=STATE_KEY,
        index=codes.index(current_language()),
        horizontal=True,
    )
    return current_language()
