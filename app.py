"""
Ballast Water Treatment System - Health Analysis
Streamlit application (ERMATECH GROUP).

Point the tool at one ship's exported data folder, choose a time window, and it
segments the ballast/deballast operations, runs the per-sensor health analysis,
and surfaces findings - each with a plain-language interpretation and an honest
status, never a bare "fault" verdict.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

# make the package importable when run as `streamlit run app.py`
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ballast_health.io.discovery import build_inventory
from ballast_health.analysis.engine import analyze_dataset, EngineConfig
from ballast_health.io.readers import DateOrder
from ballast_health.ui import theme
from ballast_health.ui.views import (
    render_overview, render_findings, render_operations, render_channel_health,
    render_alarms, render_common_mode, render_operation_timeline,
    render_trace_explorer, render_sensor_trends,
)


# brand icon as the page favicon (fall back gracefully if unavailable)
try:
    from PIL import Image as _PILImage
    _page_icon = _PILImage.open(theme.icon_path())
except Exception:
    _page_icon = "🌊"

st.set_page_config(
    page_title="BWTS Health Analysis - ERMATECH GROUP",
    page_icon=_page_icon,
    layout="wide",
)

# resolve the active theme (light/dark) so custom CSS matches it even when the
# user toggles the theme in-app rather than via their OS setting
try:
    _theme_type = st.context.theme.type
except Exception:
    _theme_type = None
st.markdown(theme.app_css(_theme_type), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Header (ERMATECH GROUP logo)
# ---------------------------------------------------------------------------
st.markdown(theme.header_html(), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached helpers
#   - inventory building is pure and safe to cache (no data read, just a file
#     scan); it is called on every rerun so caching keeps reruns instant.
#   - the analysis itself is NOT cached: it runs only when the user clicks
#     "Run analysis", and its result is stored in st.session_state so it
#     persists across the reruns triggered by any other interaction (tabs,
#     graph selectors, the PDF button). This is what stops the app from losing
#     the result and dropping back to the prompt on every click.
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _load_inventory(path: str, name: str):
    return build_inventory(path, name=name)


def _effective_order(result, override):
    if override is not None:
        return override
    if result is not None and result.date_format and result.date_format.order:
        return result.date_format.order
    return DateOrder.MDY


# ---------------------------------------------------------------------------
# Sidebar: data source + period + settings + Run
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Data source")
    data_root = st.text_input(
        "Folder containing the ship's exported data",
        value="",
        help="Point to one vessel's extracted export folder (the folder that "
             "contains its Log and Alarm directories).",
    )

    inv = None
    ship_name = ""
    if data_root and os.path.isdir(data_root):
        ship_name = os.path.basename(os.path.normpath(data_root))
        try:
            inv = _load_inventory(data_root, ship_name)
            st.success(f"Loaded **{ship_name}** — {len(inv.signals)} signals")
        except Exception as e:
            st.error(f"Could not read this folder: {e}")
    elif data_root:
        st.warning("That path is not a folder.")

    win_start = win_end = None
    date_order_override = None

    if inv is not None:
        # detect the date format up front so we can show / ask if needed
        from ballast_health.analysis.date_format import detect_date_format, DateDecision
        date_det = detect_date_format(inv)

        if date_det.decision is DateDecision.DETECTED:
            st.caption(f"📅 Date format detected: "
                       f"{'day-first DD/MM' if date_det.order.name=='DMY' else 'month-first MM/DD'} "
                       f"(proven from your data).")
        elif date_det.decision is DateDecision.DETECTED_ROLLOVER:
            st.caption(f"📅 Date format detected from a month rollover: "
                       f"{'day-first DD/MM' if date_det.order.name=='DMY' else 'month-first MM/DD'}.")
        elif date_det.decision is DateDecision.INFERRED:
            st.caption(f"📅 Date format inferred: "
                       f"{'day-first DD/MM' if date_det.order.name=='DMY' else 'month-first MM/DD'} "
                       f"(from how the day field varies — strong inference).")
        elif date_det.decision is DateDecision.ISO:
            st.caption("📅 Dates are ISO-8601 (unambiguous).")
        elif date_det.decision is DateDecision.ASSUMED:
            st.warning("📅 Couldn't determine the date format from this data, so it "
                       "was **assumed** month-first (MM/DD). If you know it's "
                       "different, set it below.")
            choice = st.radio("Date format",
                              ["Assume month-first (MM/DD)", "It's day-first (DD/MM)"],
                              index=0, key="date_fmt_assumed")
            if choice.startswith("It's day-first"):
                date_order_override = DateOrder.DMY
        elif date_det.decision is DateDecision.AMBIGUOUS:
            st.warning("📅 The date format can't be determined for this data. "
                       "Please choose which format the dates are in:")
            choice = st.radio("Date format",
                              ["Month-first (MM/DD)", "Day-first (DD/MM)"],
                              index=0, key="date_fmt_ambiguous")
            date_order_override = (DateOrder.DMY if choice.startswith("Day-first")
                                   else DateOrder.MDY)

        st.markdown("### Analysis period")
        st.caption("Restricting the period keeps the analysis fast and focused. "
                   "Leave unchecked to analyse everything available.")
        use_window = st.checkbox("Limit to a date range", value=False)
        if use_window:
            c1, c2 = st.columns(2)
            with c1:
                d0 = st.date_input("From", value=None, key="from_date")
            with c2:
                d1 = st.date_input("To", value=None, key="to_date")
            if d0:
                win_start = datetime.combine(d0, datetime.min.time(), tzinfo=timezone.utc)
            if d1:
                win_end = datetime.combine(d1, datetime.max.time(), tzinfo=timezone.utc)

        st.markdown("### Settings")
        baseline_mode = st.selectbox(
            "Baseline for comparison",
            options=["similarity", "leave_one_out", "prior_only"],
            index=0,
            help="How each operation is compared against others. 'similarity' "
                 "compares against operations of similar duration (recommended).",
        )

        run_clicked = st.button("Run analysis", use_container_width=True, type="primary")
    else:
        run_clicked = False
        baseline_mode = "similarity"


# ---------------------------------------------------------------------------
# Run the analysis ONLY when the button is clicked, and store it in session
# state so it survives later reruns from other interactions.
# ---------------------------------------------------------------------------
if run_clicked and inv is not None:
    with st.spinner("Analysing — segmenting operations and checking sensor health…"):
        try:
            override = date_order_override
            cfg = EngineConfig(baseline_mode=baseline_mode, date_order_override=override)
            result = analyze_dataset(
                inv, config=cfg, window_start=win_start, window_end=win_end,
            )
            st.session_state["bh_result"] = result
            st.session_state["bh_ship"] = ship_name
            st.session_state["bh_data_root"] = data_root
            st.session_state["bh_eff_order"] = _effective_order(result, override).name
            # a fresh run invalidates any previously generated PDF
            st.session_state.pop("bh_pdf", None)
        except Exception as e:
            st.error(f"Analysis failed: {e}")


# ---------------------------------------------------------------------------
# Main panel
# ---------------------------------------------------------------------------
if inv is None and "bh_result" not in st.session_state:
    st.markdown(
        """
        <div class="info-note">
          <b>Getting started.</b> Enter the path to one vessel's exported data
          folder in the sidebar, set your options, and click <b>Run analysis</b>.
          The tool detects the ballast and deballast operations in your chosen
          period, checks each sensor's health, and explains anything unusual —
          distinguishing real faults from normal operational change, signal-loss
          (broken-wire) patterns, and possible ship-motion effects.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

if "bh_result" not in st.session_state:
    st.info("Set your options in the sidebar, then **Run analysis**.")
    st.stop()


# we have a result — use the stored one (persists across interactions)
result = st.session_state["bh_result"]
ship_name = st.session_state.get("bh_ship", "vessel")
stored_root = st.session_state.get("bh_data_root", data_root)
eff_order = DateOrder[st.session_state.get("bh_eff_order", "MDY")]

# rebuild the (cached, lightweight) inventory for trace loading / PDF
inv_for_render = None
try:
    if stored_root and os.path.isdir(stored_root):
        inv_for_render = _load_inventory(stored_root, ship_name)
except Exception:
    inv_for_render = None


# insufficient-data banner (honest about what can/can't be concluded)
if result.insufficient_data:
    st.markdown(
        f"""<div class="mini-flag">⚠️ {result.insufficient_reason}</div>""",
        unsafe_allow_html=True,
    )

if not result.operations:
    st.warning("No operations were found for this ship and period. "
               "Try widening the date range, or check the data folder.")
    st.stop()


# ---- Report (PDF) — in the sidebar, now that a result exists ----
with st.sidebar:
    st.markdown("### Report")
    st.caption("Generate a polished PDF report for this ship and period.")
    if st.button("Generate PDF report", use_container_width=True):
        with st.spinner("Building the report…"):
            try:
                from ballast_health.ui.report import build_report
                pdf_bytes = build_report(result, inv=inv_for_render, date_order=eff_order)
                st.session_state["bh_pdf"] = pdf_bytes
            except Exception as e:
                st.error(f"Could not build the report: {e}")
    if st.session_state.get("bh_pdf"):
        st.download_button(
            "⬇ Download report",
            data=st.session_state["bh_pdf"],
            file_name=f"BWTS_Health_Report_{ship_name}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Tabs — graphs are woven into the relevant tabs (no separate Graphs section)
# ---------------------------------------------------------------------------
tab_overview, tab_findings, tab_ops, tab_channels, tab_alarms = st.tabs(
    ["Overview", "Findings", "Operations", "Sensor health", "Alarms"]
)

with tab_overview:
    render_overview(result)
    render_operation_timeline(result)     # timeline graph here
    render_common_mode(result)

with tab_findings:
    render_findings(result)

with tab_ops:
    render_operations(result)
    render_trace_explorer(result, inv_for_render, eff_order)   # trace graph here

with tab_channels:
    render_channel_health(result)
    render_sensor_trends(result)          # trend graph here

with tab_alarms:
    render_alarms(result)
