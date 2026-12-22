"""Reusable UI pieces: KPI cards, table view and number formatting per language."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import streamlit as st

from components.i18n import current_language, t

COMPACT_SUFFIXES = {
    "en": ((1e9, "B"), (1e6, "M"), (1e3, "K")),
    "id": ((1e9, " miliar"), (1e6, " juta"), (1e3, " ribu")),
}


def _localize(text: str, lang: str | None) -> str:
    """Swap separators for Indonesian: 12,345.6 becomes 12.345,6."""
    if (lang or current_language()) == "id":
        return text.translate(str.maketrans(",.", ".,"))
    return text


def fmt_int(value: float, lang: str | None = None) -> str:
    """12345.6 -> '12,346' (en) or '12.346' (id)."""
    return _localize(f"{value:,.0f}", lang)


def fmt_decimal(value: float, digits: int = 3, lang: str | None = None) -> str:
    """0.4694 -> '0.469' (en) or '0,469' (id)."""
    return _localize(f"{value:.{digits}f}", lang)


def fmt_pct(value: float, digits: int = 1, signed: bool = False, lang: str | None = None) -> str:
    """0.2351 -> '23.5%' (fractions in, percent out); ``signed`` adds +/-."""
    sign = "+" if signed and value > 0 else ""
    return _localize(f"{sign}{100 * value:.{digits}f}%", lang)


def fmt_compact(value: float, lang: str | None = None) -> str:
    """Large numbers in short form: 3_480_438 -> '3.48M' (en) or '3,48 juta' (id)."""
    lang = lang or current_language()
    for size, suffix in COMPACT_SUFFIXES[lang]:
        if abs(value) >= size:
            number = f"{value / size:.2f}".rstrip("0").rstrip(".")
            return _localize(number, lang) + suffix
    return _localize(f"{value:.0f}", lang)


@dataclass(frozen=True)
class Kpi:
    label: str
    value: str
    caption: str | None = None
    help: str | None = None


def kpi_card(kpi: Kpi) -> None:
    """One bordered KPI card: label, big value, optional caption."""
    with st.container(border=True, height="stretch"):
        st.metric(kpi.label, kpi.value, help=kpi.help)
        if kpi.caption:
            st.caption(kpi.caption)


def kpi_row(kpis: list[Kpi], columns: int | None = None) -> None:
    """Lay KPI cards out in equal columns (wraps to a new row after ``columns`` cards)."""
    columns = columns or len(kpis)
    for start in range(0, len(kpis), columns):
        for col, kpi in zip(st.columns(columns), kpis[start : start + columns], strict=False):
            with col:
                kpi_card(kpi)


def table_view(df: pd.DataFrame) -> None:
    """The numbers behind a chart, collapsed by default."""
    with st.expander(t("common.table_view")):
        st.dataframe(df, hide_index=True, width="stretch")


def csv_bytes(df: pd.DataFrame) -> bytes:
    """CSV with a byte order mark, so Excel reads accents and symbols correctly."""
    return df.to_csv(index=False).encode("utf-8-sig")


def csv_button(df: pd.DataFrame, file_name: str) -> None:
    """Download the filtered rows; the file is only built when the button is clicked."""
    st.download_button(
        t("common.download", rows=fmt_int(len(df))),
        data=lambda: csv_bytes(df),
        file_name=file_name,
        mime="text/csv",
        icon=":material/download:",
        on_click="ignore",
    )
