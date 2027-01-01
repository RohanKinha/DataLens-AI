"""
Utility Helpers for DataLens AI
Shared formatting and display helpers used across the app.
"""

import pandas as pd
import numpy as np
from typing import Any


def fmt_number(val: Any, decimals: int = 2) -> str:
    """Format a number nicely for display (handles int, float, NaN)."""
    try:
        if pd.isna(val):
            return "N/A"
        if isinstance(val, (int, np.integer)):
            return f"{int(val):,}"
        return f"{float(val):,.{decimals}f}"
    except Exception:
        return str(val)


def pct_bar(pct: float, width: int = 20) -> str:
    """Generate a simple text percentage bar."""
    filled = int(pct / 100 * width)
    return "█" * filled + "░" * (width - filled) + f" {pct:.1f}%"


def truncate_df_for_display(df: pd.DataFrame, max_rows: int = 500) -> pd.DataFrame:
    """Return a copy of the DataFrame limited to max_rows for safe display."""
    if len(df) > max_rows:
        return df.head(max_rows)
    return df


def get_quality_badge(missing_pct: float, duplicate_pct: float) -> tuple[str, str]:
    """
    Return (label, color_hex) quality badge based on missing value and duplicate rates.
    """
    score = 100 - missing_pct - (duplicate_pct * 0.5)
    if score >= 90:
        return "Excellent", "#00C853"
    elif score >= 75:
        return "Good", "#64DD17"
    elif score >= 55:
        return "Fair", "#FFD600"
    else:
        return "Poor", "#FF1744"


def skewness_label(skew: float) -> str:
    """Return a human-readable label for a skewness value."""
    if abs(skew) < 0.5:
        return "approximately symmetric"
    elif skew > 1.0:
        return "highly right-skewed (positive)"
    elif skew > 0.5:
        return "moderately right-skewed"
    elif skew < -1.0:
        return "highly left-skewed (negative)"
    else:
        return "moderately left-skewed"


def dtype_icon(dtype_str: str) -> str:
    """Return an emoji icon for a data type string."""
    dtype_str = dtype_str.lower()
    if "int" in dtype_str or "float" in dtype_str:
        return "🔢"
    elif "object" in dtype_str or "string" in dtype_str:
        return "🔤"
    elif "bool" in dtype_str:
        return "☑️"
    elif "datetime" in dtype_str:
        return "📅"
    elif "category" in dtype_str:
        return "🏷️"
    else:
        return "❓"


def safe_divide(a, b, default=0):
    """Safe division that returns default if b is 0."""
    try:
        return a / b if b != 0 else default
    except Exception:
        return default


CARD_CSS = """
<style>
:root { --surface:#172338; --edge:#25364E; --muted:#A5B6CE; --sky:#38BDF8; }
[data-testid="stAppViewContainer"] {background:#0B1120;}
[data-testid="stHeader"] {background:transparent;height:2.8rem;}
[data-testid="stMainBlockContainer"] {padding:3rem 2.3rem 4rem;max-width:1450px;}
[data-testid="stSidebar"] {background:var(--surface);border-right:1px solid var(--edge);}
[data-testid="stSidebarUserContent"] {padding:0 .25rem 1rem;}
[data-testid="stSidebarHeader"] {height:3rem;}
.brand {display:flex;gap:12px;align-items:center;font-weight:750;color:var(--sky);
        font-size:1.35rem;letter-spacing:-.6px;margin:0 8px 1.35rem;}
.brand span {width:23px;height:23px;border:3px solid var(--sky);border-radius:50%;
             box-shadow:inset 0 0 0 3px #172338;background:linear-gradient(135deg,#38BDF8,#8B5CF6);}
.st-key-navigation [data-testid="stVerticalBlock"], .st-key-navigation {gap:.36rem;}
.st-key-navigation button > div {width:100%;justify-content:flex-start;}
.st-key-navigation button {justify-content:flex-start !important;padding:.48rem .78rem;
    border:1px solid transparent;border-radius:9px;background:transparent;color:#D7E3F4;}
.st-key-navigation button[kind="primary"] {background:#243F5C;color:#F8FAFC;}
.st-key-navigation button[kind="primary"] span {color:#7DD3FC;}
.st-key-navigation button:hover {background:#243650;color:#7DD3FC;border-color:#354D6A;}
[class*="st-key-panel_"] {padding:1rem;gap:.6rem;}
[data-testid="stMetric"], [class*="st-key-panel_"] {
    background:var(--surface);border:1px solid var(--edge) !important;border-radius:14px;}
[data-testid="stMetric"] {padding:1rem 1.2rem;}
[data-testid="stMetricLabel"] p, .stCaptionContainer p, [data-testid="stCaptionContainer"] p {color:var(--muted) !important;}
[data-testid="stMetricValue"] {font-size:1.95rem;font-weight:650;letter-spacing:-.6px;}
[data-testid="stPlotlyChart"] {background:var(--surface);border-radius:12px;overflow:hidden;}
[data-testid="stSelectbox"] [data-baseweb="select"] > div {background:#111C30;border-color:#324763;}
h1 {font-size:1.6rem !important;letter-spacing:-.6px;padding:.25rem 0 !important;}
hr {margin:.5rem 0 !important;border-color:#304059;}
.info-box,.chat-user,.chat-assistant {background:var(--surface);color:#D6E2F4;border-radius:10px;
    border-left:3px solid var(--sky);padding:1rem;}
.chat-user {border-color:#A78BFA;}
.section-divider {height:1px;background:var(--edge);margin:1rem 0;}
@media(max-width:760px){
    [data-testid="stMainBlockContainer"] {padding:3.2rem 1rem;}
    [data-testid="stMetric"] {padding:.65rem 1rem;}
}
</style>
"""
