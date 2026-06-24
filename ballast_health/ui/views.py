"""
UI views: render functions for each panel of the Streamlit app.

These translate the engine's AnalysisResult into clear, honest displays. The
guiding principle (per the project's standards): state what was observed, label
it honestly, explain it in plain language, and leave the decision to the human.
Nothing is dressed up as more certain than the data warrants.
"""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from . import theme


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------
def render_overview(result) -> None:
    st.markdown("### Overview")

    df = result.interpreted_findings
    n_high = 0
    n_med = 0
    if df is not None and not df.empty:
        n_high = int((df["status"].isin(["likely_fault", "signal_loss"])).sum())
        n_med = int((df["status"] == "suspicious").sum())

    cols = st.columns(4)
    _metric(cols[0], "Operations", len(result.operations))
    _metric(cols[1], "Live sensors", len(result.live_channels))
    _metric(cols[2], "Needs attention", n_high, colour=theme.FIRE_BRICK if n_high else None)
    _metric(cols[3], "To review", n_med, colour=theme.AMBER if n_med else None)

    # operation timeline summary
    ops = result.operations
    if ops:
        durs = [o.duration_minutes for o in ops]
        span_lo = min(o.start for o in ops)
        span_hi = max(o.end for o in ops)
        st.caption(
            f"Period analysed: {span_lo:%Y-%m-%d} → {span_hi:%Y-%m-%d} · "
            f"operation durations {min(durs):.0f}–{max(durs):.0f} min"
        )

    # headline findings
    if df is not None and not df.empty:
        head = df[df["status"].isin(["likely_fault", "signal_loss"])].head(6)
        if not head.empty:
            st.markdown("#### Most important findings")
            for _, r in head.iterrows():
                _finding_card(r)
        else:
            st.markdown(
                f"""<div class="info-note">No high-severity faults identified in
                this period. Items worth a look are under <b>Findings</b>.</div>""",
                unsafe_allow_html=True,
            )


def render_operation_timeline(result) -> None:
    """Operation timeline graph (placed in the Overview tab)."""
    from . import charts
    ops = result.operations
    if not ops:
        return
    fig = charts.operation_timeline_figure(result)
    if fig is not None:
        st.markdown("#### Operation timeline")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Each bar is one operation; the gaps between bars are the "
                   "voyages in between. Red bars were flagged for review.")


def render_trace_explorer(result, inv, date_order) -> None:
    """Sensor-trace explorer (placed in the Operations tab): pick an operation
    and a signal, see the actual signal curve so a finding can be judged."""
    from . import charts
    ops = result.operations
    if not ops or inv is None:
        return
    st.markdown("#### Look at a sensor during an operation")
    st.caption("See the actual signal so you can judge a finding for yourself.")
    op_labels = {f"Operation {o.index} ({o.start:%Y-%m-%d %H:%M}, {o.duration_minutes:.0f} min)": o
                 for o in ops}
    live = result.live_channels or list(result.channel_health.keys())
    name_to_tag = _unique_labels(result, live)
    if not name_to_tag:
        return
    c1, c2 = st.columns(2)
    with c1:
        op_choice = st.selectbox("Operation", list(op_labels.keys()),
                                 key="trace_op")
    with c2:
        sig_choice = st.selectbox("Signal", sorted(name_to_tag.keys()),
                                  key="trace_sig")
    if op_choice and sig_choice:
        op = op_labels[op_choice]
        tag = name_to_tag[sig_choice]
        ts, vals = charts.load_operation_trace(inv, tag, op, date_order)
        if ts is not None and len(ts) > 0:
            df = result.interpreted_findings
            flagged = False
            if df is not None and not df.empty:
                flagged = not df[(df["tag"] == tag)
                                 & (df["operation"].astype(str) == str(op.index))
                                 & (df["status"].isin(["likely_fault", "signal_loss", "suspicious"]))].empty
            from ..analysis.signal_reference import spec_for_tag
            unit = spec_for_tag(tag).unit or ""
            fig = charts.sensor_trace_figure(ts, vals, signal_name=sig_choice,
                                             unit=unit, flagged=flagged)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("This signal has no data during that operation "
                    "(it may not have been active then).")


def render_sensor_trends(result) -> None:
    """Across-operation trend graph (placed in the Sensor health tab)."""
    from . import charts
    trend_tags = [t for t, s in result.summaries.items() if len(s) >= 3]
    if not trend_tags:
        return
    st.markdown("#### Trends across operations")
    st.caption("How a sensor's per-operation average moved over successive "
               "operations — a rising or falling trend can signal gradual change "
               "(for example a clogging filter).")
    tnames = _unique_labels(result, trend_tags)
    tchoice = st.selectbox("Sensor", sorted(tnames.keys()), key="trend_sensor")
    if tchoice:
        fig = charts.trend_figure(result, tnames[tchoice], metric="mean")
        if fig is not None:
            st.plotly_chart(fig, use_container_width=True)


def render_common_mode(result) -> None:
    """Surface common-mode disturbances as explicit human-facing mini-flags."""
    flags = getattr(result, "common_mode_flags", [])
    if not flags:
        return
    st.markdown("#### Possible common-mode disturbances")
    st.caption("Several hydraulic sensors moved together in these operations. "
               "This can be vessel motion, sloshing, or a process-wide effect — "
               "not necessarily a sensor fault. Flagged for your judgement; no "
               "cause is asserted.")
    for f in flags:
        sigs = html.escape(", ".join(f.signals[:6]))
        st.markdown(
            f"""<div class="mini-flag">🌊 Operation {f.operation_index}: """
            f"""{f.n_signals} hydraulic sensors moved together ({sigs}). """
            f"""Possible vessel motion / sloshing / process-wide transient — """
            f"""your review.</div>""",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Findings
# ---------------------------------------------------------------------------
def render_findings(result) -> None:
    st.markdown("### Findings")
    df = result.interpreted_findings
    if df is None or df.empty:
        st.markdown(
            f"""<div class="info-note">No findings to report for this period.</div>""",
            unsafe_allow_html=True,
        )
        return

    # filters
    statuses = list(df["status"].unique())
    default_focus = [s for s in ["likely_fault", "signal_loss", "suspicious"] if s in statuses]
    c1, c2 = st.columns([3, 1])
    with c1:
        chosen = st.multiselect(
            "Show statuses",
            options=statuses,
            default=default_focus or statuses,
            format_func=theme.status_label,
        )
    with c2:
        min_sev = st.slider("Min severity", 0.0, 1.0, 0.0, 0.05)

    view = df[df["status"].isin(chosen) & (df["severity"] >= min_sev)]
    view = view.sort_values("severity", ascending=False)

    st.caption(f"{len(view)} finding(s) shown.")
    for _, r in view.iterrows():
        _finding_card(r)


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------
def render_operations(result) -> None:
    st.markdown("### Operations")
    ops = result.operations
    if not ops:
        st.info("No operations detected.")
        return
    rows = []
    # count findings per operation
    df = result.interpreted_findings
    for o in ops:
        n_find = 0
        if df is not None and not df.empty:
            n_find = int((df["operation"].astype(str) == str(o.index)).sum())
        cm = result.common_mode.get(o.index)
        rows.append({
            "Operation": o.index,
            "Start": o.start.strftime("%Y-%m-%d %H:%M"),
            "End": o.end.strftime("%Y-%m-%d %H:%M"),
            "Duration (min)": round(o.duration_minutes, 1),
            "Findings": n_find,
            "Common-mode": "yes" if (cm and cm.is_common_mode) else "",
        })
    st.dataframe(_drop_empty_columns(pd.DataFrame(rows)),
                 use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Channel health
# ---------------------------------------------------------------------------
def render_channel_health(result) -> None:
    st.markdown("### Sensor health")
    summ = result.channel_health_summary or {}
    if summ:
        cols = st.columns(len(summ))
        for col, (cls, n) in zip(cols, summ.items()):
            _metric(col, cls.replace("_", " ").title(), n)

    st.caption("Channels that are structurally dead (unpopulated PLC slots, or "
               "permanently at the 4-20 mA signal-loss floor) are excluded from "
               "the analysis automatically.")

    # signal-loss findings (first-class, never downgraded)
    if result.signal_loss_findings:
        st.markdown("#### Signal-loss (broken-wire) findings")
        for slf in result.signal_loss_findings:
            st.markdown(
                f"""<div class="finding" style="border-left-color:{theme.FIRE_BRICK}">
                <span class="sig">{html.escape(slf.signal)}</span>
                <div class="interp">{html.escape(slf.description)}</div></div>""",
                unsafe_allow_html=True,
            )

    # full channel table
    if result.channel_health:
        rows = []
        for tag, h in sorted(result.channel_health.items()):
            rows.append({
                "Signal": _friendly(result, tag),
                "Tag": tag,
                "Class": h.cls.value,
                "Min": None if h.vmin is None else round(h.vmin, 3),
                "Max": None if h.vmax is None else round(h.vmax, 3),
                "Signal-loss %": round(h.signal_loss_fraction * 100, 1),
                "Note": h.note,
            })
        with st.expander("All channels"):
            st.dataframe(_drop_empty_columns(pd.DataFrame(rows)),
                         use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Alarms
# ---------------------------------------------------------------------------
def render_alarms(result) -> None:
    st.markdown("### Alarms")
    alarms = result.alarms
    if alarms is None or (hasattr(alarms, "empty") and alarms.empty):
        st.markdown(
            f"""<div class="info-note">No alarm log was found or parsed for this
            vessel.</div>""",
            unsafe_allow_html=True,
        )
        return

    crit = alarms[alarms["severity"] == "Critical"]
    noncrit = alarms[alarms["severity"] != "Critical"]

    # summary counts
    c1, c2, c3 = st.columns(3)
    _metric(c1, "Critical alarms", len(crit), colour=theme.FIRE_BRICK)
    _metric(c2, "Non-critical alarms", len(noncrit), colour=theme.AMBER)
    _metric(c3, "Total alarms", len(alarms))

    # --- one combined frequency table, per subsystem ---
    st.markdown("#### Alarm frequency by subsystem")
    st.caption("Critical and non-critical counts side by side for each subsystem, "
               "with a total per subsystem and an overall total row.")

    crit_by = crit["subsystem"].value_counts()
    noncrit_by = noncrit["subsystem"].value_counts()
    subsystems = sorted(set(crit_by.index) | set(noncrit_by.index))

    rows = []
    for s in subsystems:
        c = int(crit_by.get(s, 0))
        nc = int(noncrit_by.get(s, 0))
        rows.append({
            "Subsystem": s,
            "Critical": c,
            "Non-critical": nc,
            "Total": c + nc,
        })
    freq = pd.DataFrame(rows)
    if not freq.empty:
        # sort by total descending so the busiest subsystems are on top
        freq = freq.sort_values("Total", ascending=False).reset_index(drop=True)
        # overall total row
        total_row = {
            "Subsystem": "TOTAL",
            "Critical": int(freq["Critical"].sum()),
            "Non-critical": int(freq["Non-critical"].sum()),
            "Total": int(freq["Total"].sum()),
        }
        freq = pd.concat([freq, pd.DataFrame([total_row])], ignore_index=True)
        st.dataframe(freq, use_container_width=True, hide_index=True)

    # --- detailed logs (kept available, with empty columns removed) ---
    if not crit.empty:
        with st.expander(f"Critical alarm log ({len(crit)})"):
            st.dataframe(_alarm_table(crit), use_container_width=True, hide_index=True)
    if not noncrit.empty:
        with st.expander(f"Non-critical alarm log ({len(noncrit)})"):
            st.dataframe(_alarm_table(noncrit), use_container_width=True, hide_index=True)


def _alarm_table(df) -> "pd.DataFrame":
    """Prepare an alarm log for display: drop entirely-empty columns, stringify
    timestamps, and use friendly column names."""
    show = _drop_empty_columns(df)

    # stringify any remaining timestamp columns for display
    for col in ("timestamp", "rtn_timestamp"):
        if col in show.columns:
            show[col] = show[col].astype(str)

    rename = {
        "timestamp": "Time",
        "rtn_timestamp": "Returned",
        "severity": "Severity",
        "subsystem": "Subsystem",
        "variable": "Variable",
        "code": "Code",
        "message": "Message",
        "group": "Source",
    }
    show = show.rename(columns={k: v for k, v in rename.items() if k in show.columns})
    return show


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _metric(col, label: str, value, colour: str = None) -> None:
    c = colour or theme.PRUSSIAN_BLUE
    col.markdown(
        f"""<div class="metric-card">
        <div class="value" style="color:{c}">{value}</div>
        <div class="label">{html.escape(str(label))}</div></div>""",
        unsafe_allow_html=True,
    )


def _finding_card(r) -> None:
    status = r.get("status", "")
    colour = theme.status_colour(status)
    label = theme.status_label(status)
    signal = html.escape(str(r.get("signal", "")))
    detector = html.escape(str(r.get("detector", "")))
    op = html.escape(str(r.get("operation", "")))
    sev = r.get("severity", 0.0)
    interp = html.escape(str(r.get("interpretation", "")))
    corro = " · corroborated by alarm" if r.get("corroborated") else ""
    st.markdown(
        f"""<div class="finding" style="border-left-color:{colour}">
          <div style="display:flex;justify-content:space-between;align-items:center">
            <span class="sig">{signal}</span>
            <span class="status-pill" style="background:{colour}">{label}</span>
          </div>
          <div class="meta">{detector} · operation {op} · severity {sev:.2f}{corro}</div>
          <div class="interp">{interp}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def _drop_empty_columns(df: "pd.DataFrame") -> "pd.DataFrame":
    """Drop any column that is entirely empty in this data.

    A column counts as empty when every value is null or, as text, one of the
    'empty' tokens (blank, 'none', 'nat', 'nan'). This is a data-driven check:
    a column only ever blank for the current result is removed, so structurally
    unused fields (e.g. a return-time that is never populated, a common-mode
    column when no operation showed common-mode) don't clutter the table.
    """
    if df is None or len(df) == 0:
        return df
    out = df.copy()
    for col in list(out.columns):
        series = out[col]
        as_text = series.astype(str).str.strip().str.lower()
        is_empty = series.isna() | as_text.isin(["none", "nat", "nan", ""])
        if bool(is_empty.all()):
            out = out.drop(columns=[col])
    return out


def _unique_labels(result, tags) -> dict:
    """Map a list of tags to unique display labels -> {label: tag}.

    Uses each tag's friendly name, but when two tags share a friendly name the
    raw tag is appended so neither is lost from a picker. Order of ``tags`` is
    preserved in the returned dict.
    """
    from collections import Counter
    names = {t: _friendly(result, t) for t in tags}
    counts = Counter(names.values())
    out = {}
    for t in tags:
        name = names[t]
        label = name if counts[name] == 1 else f"{name} · {t}"
        # guard against any residual collision (shouldn't happen, tags unique)
        while label in out:
            label += "."
        out[label] = t
    return out


def _friendly(result, tag: str) -> str:
    from ..analysis.signal_names import map_signal_name, UNMAPPED_LABEL
    name = map_signal_name(tag)
    # if the tag has no friendly name, show the raw tag rather than "Unmapped"
    # so the engineer can still see which signal it is
    if not name or name == UNMAPPED_LABEL:
        return tag
    return name
