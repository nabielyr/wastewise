"""Plotly chart helpers with one consistent style across pages.

Colour follows the model, never its position: green LightGBM, blue Ridge, orange moving average.
Those three pass a colour-blind separation check on the app background. The naive forecast is
the reference, so it is grey and dashed. Pages also offer the numbers as a table.
"""

from __future__ import annotations

from textwrap import wrap

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.i18n import current_language, t

INK, MUTED, GRID = "#1F2A24", "#6F7B75", "#E4E9E6"
ACCENT = "#0E8A5F"
MODEL_COLORS = {
    "actual": INK,
    "naive": MUTED,
    "ma4": "#E08A00",
    "ridge": "#2A6FD0",
    "lgbm": ACCENT,
}
# Policy names used in the simulation tables -> model key used for colours and labels
MODEL_OF_POLICY = {
    "naive": "naive",
    "moving average (4w)": "ma4",
    "ridge": "ridge",
    "lightgbm": "lgbm",
}
FONT = "Source Sans Pro, Segoe UI, sans-serif"


def model_label(key: str) -> str:
    """Translated display name of a model key such as ``lgbm``."""
    return t(f"model.{key}")


def wrap_label(label: str, width: int = 24) -> str:
    """Break long axis labels over two or more lines so they stay readable on phones."""
    return "<br>".join(wrap(label, width)) or label


def number_ticks() -> str | None:
    """Full numbers in Indonesian, where Plotly's "M" (million) would read as "miliar"."""
    return "," if current_language() == "id" else None


def style_figure(fig: go.Figure, height: int = 360, legend: bool = True) -> go.Figure:
    """Shared layout: transparent background, light grid, legend on top, local number format."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT, "color": INK, "size": 13},
        height=height,
        margin={"l": 8, "r": 16, "t": 36 if legend else 12, "b": 8},
        showlegend=legend,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0, "title": None},
        separators=",." if current_language() == "id" else ".,",
        bargap=0.35,
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    return fig


def line_chart(
    df: pd.DataFrame,
    x: str,
    models: dict[str, str],
    x_title: str,
    y_title: str,
    height: int = 360,
) -> go.Figure:
    """One line per model; ``models`` maps a model key to its column in ``df``."""
    fig = go.Figure()
    for key, column in models.items():
        dash = "dash" if key == "naive" else "solid"
        fig.add_scatter(
            x=df[x],
            y=df[column],
            name=model_label(key),
            mode="lines",
            line={"color": MODEL_COLORS[key], "width": 2, "dash": dash},
            hovertemplate="%{y:,.0f}",
        )
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title=x_title)
    fig.update_yaxes(title=y_title, rangemode="tozero", tickformat=number_ticks())
    return style_figure(fig, height, legend=len(models) > 1)


def bar_chart(
    labels: list[str],
    values: list[float],
    x_title: str,
    text: list[str] | None = None,
    colors: str | list[str] = ACCENT,
    height: int | None = None,
) -> go.Figure:
    """Horizontal bars, first label on top, with optional value labels at the bar ends.

    Labelled bars need no number axis, so its ticks are hidden (long ones collide on phones).
    """
    fig = go.Figure(
        go.Bar(
            x=values,
            y=[wrap_label(label) for label in labels],
            orientation="h",
            text=text,
            textposition="outside",
            cliponaxis=False,
            marker={"color": colors, "cornerradius": 4},
            hovertemplate="%{y}: %{text}<extra></extra>" if text else "%{y}: %{x}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig = style_figure(fig, height or 60 + 34 * len(labels), legend=False)
    fig.update_xaxes(
        title=x_title, showgrid=True, gridcolor=GRID, zeroline=False, tickformat=number_ticks()
    )
    if text:
        fig.update_xaxes(showticklabels=False, showgrid=False)
    fig.update_layout(margin={"r": 90})
    return fig


def tradeoff_chart(curve: pd.DataFrame, current: tuple[str, dict]) -> go.Figure:
    """Waste vs unmet demand per policy, one point per buffer, with the current choice marked.

    ``curve`` comes from ``tradeoff_curve``; ``current`` is (policy, KPIs of the chosen buffer).
    """
    fig = go.Figure()
    for policy, group in curve.groupby("policy", sort=False):
        key = MODEL_OF_POLICY[policy]
        fig.add_scatter(
            x=100 * group["stockout_rate"],
            y=100 * group["waste_vs_demand"],
            customdata=100 * group["buffer"],
            name=model_label(key),
            mode="lines+markers",
            line={
                "color": MODEL_COLORS[key],
                "width": 2,
                "dash": "dash" if key == "naive" else "solid",
            },
            marker={"size": 5},
            hovertemplate=t("simulator.curve_hover"),
        )
    policy, kpis = current
    fig.add_scatter(
        x=[100 * kpis["stockout_rate"]],
        y=[100 * kpis["waste_vs_demand"]],
        name=t("simulator.current"),
        mode="markers",
        marker={
            "size": 15,
            "color": MODEL_COLORS[MODEL_OF_POLICY[policy]],
            "line": {"color": INK, "width": 2},
        },
        hovertemplate="%{x:.1f}% / %{y:.1f}%",
    )
    fig.update_xaxes(title=t("simulator.curve_x"), rangemode="tozero", showgrid=True)
    fig.update_yaxes(title=t("simulator.curve_y"), rangemode="tozero")
    fig = style_figure(fig, height=440)
    return fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False)


def dot_chart(labels: list[str], models: dict[str, list[float]], x_title: str) -> go.Figure:
    """One row per label with one dot per model; ``models`` maps a model key to percentages."""
    fig = go.Figure()
    for key, values in models.items():
        fig.add_scatter(
            x=values,
            y=labels,
            name=model_label(key),
            mode="markers",
            marker={
                "size": 11,
                "color": MODEL_COLORS[key],
                "symbol": "diamond" if key == "naive" else "circle",
                "line": {"color": "#FAFAF7", "width": 2},
            },
            hovertemplate="%{y}: %{x:.1f}%",
        )
    fig = style_figure(fig, height=90 + 30 * len(labels))
    fig.update_yaxes(autorange="reversed", showgrid=True, gridcolor=GRID, type="category")
    return fig.update_xaxes(title=x_title, rangemode="tozero", showgrid=True, gridcolor=GRID)


def show_chart(fig: go.Figure, key: str) -> None:
    """Render a figure at full width with our own style instead of Streamlit's chart theme."""
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displayModeBar": False})
