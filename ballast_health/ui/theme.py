"""
Visual theme for the Ballast Health UI.

All colours live here in one place so the palette can be swapped without touching
the rest of the UI. The values below are ERMATECH GROUP's brand palette.

Dark mode
---------
The custom CSS is written to adapt to whatever theme Streamlit is rendering
(light or dark), rather than hardcoding light colours. The approach:
  * The app background is NOT overridden, so Streamlit controls it per theme and
    its native widgets (tables, dropdowns, tabs) stay consistent with our panels.
  * Custom surfaces (cards, notes) use translucent backgrounds, so they read as a
    subtle tint on a light OR a dark base.
  * Body text inherits Streamlit's theme text colour, so it is always legible
    however dark mode was switched on (OS preference or the in-app toggle).
  * Brand-blue accents (headings, metric numbers) brighten in dark mode via a
    prefers-color-scheme media query so they keep good contrast.
  * The brand header is a fixed blue band (an intentional brand bar that works in
    both themes), with the ERMATECH GROUP logo on a white chip so it is always clear.

Severity colours are kept semantically standard (red = needs attention).
"""

from __future__ import annotations

import base64
import functools
import os

# --- ERMATECH GROUP brand palette ------------------------------------------------
PRUSSIAN_BLUE = "#0D3559"   # primary brand / chrome / headers
FIRE_BRICK = "#BF1E27"      # high severity (also a true red)
DIM_GRAY = "#606060"        # muted text / low severity / informational
WHITE_SMOKE = "#F5F5F5"     # (light) app background reference
RICH_BLACK = "#050516"      # primary text (light mode)
WHITE = "#FFFFFF"           # surfaces / cards (light mode)

# --- derived / supporting tones ---------------------------------------------
PRUSSIAN_BLUE_LIGHT = "#1B4F7E"
PRUSSIAN_BLUE_DARK = "#082238"
PRUSSIAN_BLUE_BRIGHT = "#6BA8E0"   # brand blue brightened for dark backgrounds
AMBER = "#E8A33D"           # medium severity (harmonised with the blue)
AMBER_DARK = "#B9791F"
GREEN_OK = "#2E7D5B"        # "healthy / no concern" accents
BORDER = "#E2E5E9"
MUTED_TEXT = "#6B7480"

# --- severity -> colour ------------------------------------------------------
SEVERITY_HIGH = FIRE_BRICK
SEVERITY_MEDIUM = AMBER
SEVERITY_LOW = DIM_GRAY
SEVERITY_INFO = PRUSSIAN_BLUE_LIGHT

# --- finding status -> colour (matches interpretation.FindingStatus) ---------
STATUS_COLOURS = {
    "likely_fault": FIRE_BRICK,
    "signal_loss": FIRE_BRICK,
    "suspicious": AMBER,
    "benign_explained": DIM_GRAY,
    "expected": GREEN_OK,
    "insufficient_data": DIM_GRAY,
}

STATUS_LABELS = {
    "likely_fault": "Likely fault",
    "signal_loss": "Signal loss",
    "suspicious": "Suspicious",
    "benign_explained": "Explained / low concern",
    "expected": "Expected",
    "insufficient_data": "Insufficient data",
}


def severity_colour(severity: float) -> str:
    """Map a 0..1 severity to a palette colour."""
    if severity >= 0.7:
        return SEVERITY_HIGH
    if severity >= 0.4:
        return SEVERITY_MEDIUM
    return SEVERITY_LOW


def status_colour(status: str) -> str:
    return STATUS_COLOURS.get(status, DIM_GRAY)


def status_label(status: str) -> str:
    return STATUS_LABELS.get(status, status.replace("_", " ").title())


# --- logo / icon assets ------------------------------------------------------
_ASSETS = os.path.join(os.path.dirname(__file__), "assets")


def icon_path() -> str:
    """Filesystem path to the square brand icon (for the page favicon)."""
    return os.path.join(_ASSETS, "erma_icon.png")


def logo_path() -> str:
    """Filesystem path to the full ERMATECH GROUP logo (for the PDF report)."""
    return os.path.join(_ASSETS, "erma_logo.png")


@functools.lru_cache(maxsize=2)
def _data_uri(filename: str) -> str:
    path = os.path.join(_ASSETS, filename)
    try:
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    except OSError:
        return ""


def logo_data_uri() -> str:
    """Base64 data URI of the full ERMATECH GROUP logo (for inline use in HTML)."""
    return _data_uri("erma_logo.png")


def header_html() -> str:
    """The branded header bar: app title + the ERMATECH GROUP logo on a white chip."""
    logo = logo_data_uri()
    logo_html = (f'<div class="erma-logo-chip"><img src="{logo}" '
                 f'alt="ERMATECH GROUP"/></div>'
                 if logo else '')
    return f"""
    <div class="erma-header">
      <div class="erma-header-text">
        <div class="title">Ballast Water Treatment System — Health Analysis</div>
        <div class="subtitle">Period analysis of exported sensor data · per vessel</div>
      </div>
      {logo_html}
    </div>
    """


# --- adaptive design tokens (one place; light and dark variants) -------------
# Custom elements read these CSS variables; switching the variables re-themes
# every panel at once. Body text uses `inherit` so it always follows Streamlit's
# own text colour regardless of how the theme was set.
_TOKENS_LIGHT = {
    "--bh-accent": PRUSSIAN_BLUE,
    "--bh-surface": "rgba(13, 53, 89, 0.05)",
    "--bh-surface-strong": "rgba(13, 53, 89, 0.08)",
    "--bh-border": "rgba(100, 100, 100, 0.22)",
    "--bh-amber-text": AMBER_DARK,
    "--bh-shadow": "rgba(0, 0, 0, 0.06)",
}
_TOKENS_DARK = {
    "--bh-accent": PRUSSIAN_BLUE_BRIGHT,
    "--bh-surface": "rgba(255, 255, 255, 0.05)",
    "--bh-surface-strong": "rgba(255, 255, 255, 0.08)",
    "--bh-border": "rgba(255, 255, 255, 0.16)",
    "--bh-amber-text": AMBER,
    "--bh-shadow": "rgba(0, 0, 0, 0.30)",
}


def _vars_block(tokens: dict) -> str:
    return "\n".join(f"        {k}: {v};" for k, v in tokens.items())


def app_css(theme_type: str = None) -> str:
    """App-wide CSS, written to adapt to Streamlit's light or dark theme.

    ``theme_type`` ("light"/"dark"/None) is the runtime-resolved theme from
    ``st.context.theme.type``. When provided, the matching token values are
    pinned explicitly (so the in-app theme toggle is honoured even if it differs
    from the OS setting). The ``prefers-color-scheme`` media query remains as a
    fallback for the brief moments when the runtime theme isn't known yet (first
    load / the exact rerun of a theme switch).
    """
    light_vars = _vars_block(_TOKENS_LIGHT)
    dark_vars = _vars_block(_TOKENS_DARK)

    # explicit override placed LAST so it wins over the media query when known
    override = ""
    if theme_type == "dark":
        override = f":root {{\n{dark_vars}\n      }}"
    elif theme_type == "light":
        override = f":root {{\n{light_vars}\n      }}"

    return f"""
    <style>
      /* base tokens (light) */
      :root {{
{light_vars}
      }}
      /* dark tokens via OS/browser preference (fallback path) */
      @media (prefers-color-scheme: dark) {{
        :root {{
{dark_vars}
        }}
      }}
      /* runtime-resolved theme override (honours the in-app toggle) */
      {override}

      /* NOTE: the app background is deliberately NOT set here, so Streamlit's
         theme controls it and native widgets stay consistent with our panels. */
      .main .block-container {{ padding-top: 2rem; max-width: 1200px; }}

      /* headings in brand colour (adapts for dark mode) */
      h1, h2, h3 {{ color: var(--bh-accent); font-weight: 700; }}

      /* the brand header bar — a fixed blue band that works in both themes */
      .erma-header {{
        background: linear-gradient(135deg, {PRUSSIAN_BLUE} 0%, {PRUSSIAN_BLUE_LIGHT} 100%);
        color: {WHITE};
        padding: 16px 22px;
        border-radius: 12px;
        margin-bottom: 14px;
        display: flex; align-items: center; justify-content: space-between; gap: 18px;
      }}
      .erma-header .title {{
        font-size: 1.45rem; font-weight: 700; letter-spacing: -0.01em; color: {WHITE};
      }}
      .erma-header .subtitle {{
        font-size: 0.85rem; opacity: 0.82; font-weight: 400; color: {WHITE};
      }}
      .erma-logo-chip {{
        background: {WHITE}; border-radius: 8px; padding: 8px 16px;
        display: flex; align-items: center; flex: none;
        box-shadow: 0 1px 5px rgba(0, 0, 0, 0.18);
      }}
      .erma-logo-chip img {{ height: 30px; display: block; }}

      /* metric cards (translucent surface, inherited text) */
      .metric-card {{
        background: var(--bh-surface); border: 1px solid var(--bh-border);
        border-radius: 10px; padding: 16px 18px; height: 100%;
      }}
      .metric-card .value {{ font-size: 1.7rem; font-weight: 700; color: var(--bh-accent); }}
      .metric-card .label {{
        font-size: 0.8rem; color: inherit; opacity: 0.65;
        text-transform: uppercase; letter-spacing: 0.04em;
      }}

      /* finding cards */
      .finding {{
        background: var(--bh-surface); border-radius: 8px; padding: 12px 14px;
        margin-bottom: 8px; border-left: 5px solid {DIM_GRAY};
      }}
      .finding .sig {{ font-weight: 700; color: inherit; }}
      .finding .meta {{ font-size: 0.8rem; color: inherit; opacity: 0.6; }}
      .finding .interp {{ font-size: 0.9rem; color: inherit; opacity: 0.88; margin-top: 4px; }}

      .status-pill {{
        display: inline-block; padding: 2px 10px; border-radius: 999px;
        font-size: 0.72rem; font-weight: 700; color: {WHITE};
        text-transform: uppercase; letter-spacing: 0.03em;
      }}

      .mini-flag {{
        background: rgba(232, 163, 61, 0.13); border: 1px solid rgba(232, 163, 61, 0.55);
        border-radius: 8px; padding: 10px 14px; margin-bottom: 8px;
        color: var(--bh-amber-text); font-size: 0.9rem;
      }}

      .info-note {{
        background: var(--bh-surface); border: 1px solid var(--bh-border);
        border-radius: 8px; padding: 12px 16px; color: inherit; opacity: 0.92;
        font-size: 0.9rem;
      }}

      /* primary buttons in brand colour (white text reads in both themes) */
      .stButton > button {{
        background: {PRUSSIAN_BLUE}; color: {WHITE}; border: none;
        border-radius: 8px; font-weight: 600; padding: 0.5rem 1.2rem;
      }}
      .stButton > button:hover {{ background: {PRUSSIAN_BLUE_LIGHT}; color: {WHITE}; }}
      .stButton > button:focus {{ color: {WHITE}; }}
    </style>
    """
