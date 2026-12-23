"""Tests that every UI text exists in both languages and matches how the code uses it."""

import json
import re
import string
import sys
from pathlib import Path

import pytest

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

from components.data import load_report  # noqa: E402
from components.i18n import LANGUAGES, t  # noqa: E402

TEXTS = {
    lang: json.loads((APP_DIR / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
    for lang in LANGUAGES
}
SOURCES = "\n".join(path.read_text(encoding="utf-8") for path in APP_DIR.rglob("*.py"))


def placeholders(text: str) -> set[str]:
    # Plotly hover templates use %{y}, which is not a placeholder of ours
    fields = string.Formatter().parse(re.sub(r"%\{[^}]*\}", "", text))
    return {name for _, name, _, _ in fields if name}


def test_both_languages_have_the_same_keys():
    assert set(TEXTS["id"]) == set(TEXTS["en"])


@pytest.mark.parametrize("lang", list(LANGUAGES))
def test_no_empty_texts(lang):
    assert [key for key, text in TEXTS[lang].items() if not text.strip()] == []


def test_placeholders_match_between_languages():
    different = [
        key
        for key in TEXTS["en"]
        if placeholders(TEXTS["en"][key]) != placeholders(TEXTS["id"][key])
    ]
    assert different == []


def test_every_key_used_in_code_is_translated():
    used = set(re.findall(r"""\bt\(\s*["']([^"'{}]+)["']""", SOURCES))
    assert used, "no keys found, the pattern is broken"
    assert used - set(TEXTS["en"]) == set()


def test_no_unused_keys():
    exact = set(re.findall(r"""["']([a-z0-9_]+(?:\.[a-z0-9_\-]+)+)["']""", SOURCES))
    prefixes = tuple(re.findall(r"""f["']([a-z0-9_.]+[._])\{""", SOURCES))
    unused = {key for key in TEXTS["en"] if key not in exact and not key.startswith(prefixes)}
    assert unused == set()


def test_every_model_input_has_a_readable_name():
    names = load_report("feature_importance.csv")["feature"]
    named = [n for n in names if re.fullmatch(r"orders_(lag\d+|roll\d+_\w+)", n)]
    missing = [n for n in names if n not in named and f"feature.{n}" not in TEXTS["en"]]
    assert missing == []


def test_missing_key_falls_back_to_the_key_itself():
    assert t("does.not.exist", lang="id") == "does.not.exist"
