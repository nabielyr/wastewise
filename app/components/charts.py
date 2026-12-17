"""Plotly chart helpers with one consistent style across pages."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Fixed colour per model/policy so the same forecast looks the same on every page
MODEL_COLORS = {
    "actual": "#1F2A24",
    "naive": "#9AA5A0",
    "ma4": "#C9A227",
    "moving average (4w)": "#C9A227",
    "ma12": "#D98E04",
    "seasonal_naive": "#B5651D",
    "ridge": "#3B6FB6",
    "lgbm": "#2E7D5B",
    "lightgbm": "#2E7D5B",
}
SEQUENCE = ["#2E7D5B", "#3B6FB6", "#C9A227", "#B5651D", "#7A5BA6", "#4FA3A5", "#9AA5A0"]
FONT = "Inter, Segoe UI, sans-serif"


def style_figure(fig: go.Figure, title: str | None = None, height: int = 380) -> go.Figure:
    """Apply the shared layout: white background, light grid, legend on top, compact margins."""
    fig.update_layout(
        title={"text": title, "x": 0, "font": {"size": 16}} if title else None,
        template="plotly_white",
        font={"family": FONT, "color": "#1F2A24"},
        height=height,
        margin={"l": 10, "r": 10, "t": 50 if title else 20, "b": 10},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0, "title": None},
        hovermode="x unified",
        colorway=SEQUENCE,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#E4E9E6", zeroline=False)
    return fig


def line_chart(
    df: pd.DataFrame, x: str, y: str, color: str | None = None, title: str | None = None, **kwargs
) -> go.Figure:
    """Line chart; series named after models use their fixed colours."""
    fig = px.line(df, x=x, y=y, color=color, color_discrete_map=MODEL_COLORS, **kwargs)
    return style_figure(fig, title)


def bar_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    color: str | None = None,
    title: str | None = None,
    horizontal: bool = False,
    **kwargs,
) -> go.Figure:
    """Bar chart (horizontal when ``horizontal``), with model colours when ``color`` is a model."""
    if horizontal:
        x, y = y, x
    fig = px.bar(
        df,
        x=x,
        y=y,
        color=color,
        orientation="h" if horizontal else "v",
        color_discrete_map=MODEL_COLORS,
        **kwargs,
    )
    fig = style_figure(fig, title)
    fig.update_layout(hovermode="closest")
    return fig
