"""Reusable UI pieces: KPI cards and number formatting."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st


def fmt_int(value: float) -> str:
    """12345.6 -> '12,346'."""
    return f"{value:,.0f}"


def fmt_pct(value: float, digits: int = 1, signed: bool = False) -> str:
    """0.2351 -> "23.5%" (fractions in, percent out); ``signed`` adds +/-."""
    sign = "+" if signed and value > 0 else ""
    return f"{sign}{100 * value:.{digits}f}%"


def fmt_compact(value: float) -> str:
    """Large numbers in short form: 3_480_438 -> '3.48M', 12_500 -> '12.5K'."""
    for size, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= size:
            return f"{value / size:.2f}".rstrip("0").rstrip(".") + suffix
    return f"{value:.0f}"


@dataclass(frozen=True)
class Kpi:
    label: str
    value: str
    caption: str | None = None
    help: str | None = None


def kpi_card(kpi: Kpi) -> None:
    """One bordered KPI card: label, big value, optional caption."""
    with st.container(border=True):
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
