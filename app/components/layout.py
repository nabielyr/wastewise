"""Page-wide CSS: tighter top spacing and columns that wrap instead of squeezing."""

import streamlit as st

CSS = """
<style>
[data-testid="stMainBlockContainer"] { padding-top: 3.5rem; }
[data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
/* below these widths a column moves to the next row, so numbers are never cut off */
[data-testid="stColumn"] { min-width: 9rem; }
[data-testid="stColumn"]:has([data-testid="stMetric"]) { min-width: 12rem; }
[data-testid="stColumn"]:has([data-testid="stPlotlyChart"]),
[data-testid="stColumn"]:has([data-testid="stDataFrame"]) { min-width: min(24rem, 100%); }
[data-testid="stMetricLabel"] p { white-space: normal; }
@media (max-width: 1500px) {
  [data-testid="stMetricValue"] { font-size: 1.75rem; }
}
/* four cards no longer fit: two rows of two instead of three and one */
@media (max-width: 1275px) {
  [data-testid="stColumn"]:has([data-testid="stMetric"]) { min-width: calc(50% - 1rem); }
}
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] h1 { font-size: 2rem; }
  [data-testid="stMainBlockContainer"] h3 { font-size: 1.35rem; }
  [data-testid="stColumn"],
  [data-testid="stColumn"]:has([data-testid="stMetric"]) { min-width: 100%; }
}
</style>
"""


def apply_layout() -> None:
    """Inject the shared CSS; call once per run from the entry script."""
    st.html(CSS)
