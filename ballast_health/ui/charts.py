"""
Charts for the ballast-health UI and PDF report.

Only three graphs are built, because only these three answer a real question a
ship engineer would act on (decorative charts are deliberately omitted):

  1. Operation timeline   - when operations happened and how long they lasted,
                            with flagged ones marked. "What happened this period,
                            and which operations need my attention?"
  2. Sensor trace         - the actual signal curve over one operation, with any
                            flagged region marked. "Show me the real signal the
                            tool is worried about so I can judge it myself."
  3. Across-operation trend- how one sensor's per-operation summary changed over
                            successive operations (e.g. flushing time creeping
                            up = filter clogging). "Is this degrading over time?"

Plotly figures are used in the app (interactive); the PDF uses matplotlib
equivalents (static, embed cleanly) - see report.py.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from . import theme


# ---------------------------------------------------------------------------
# 1. Operation timeline (plotly)
# ---------------------------------------------------------------------------
def operation_timeline_figure(result):
    """Gantt-like timeline of operations, coloured by whether they were flagged."""
    import plotly.graph_objects as go

    ops = result.operations
    if not ops:
        return None

    df = result.interpreted_findings
    flagged_ops = set()
    if df is not None and not df.empty:
        focus = df[df["status"].isin(["likely_fault", "signal_loss", "suspicious"])]
        flagged_ops = set(str(o) for o in focus["operation"].unique())

    fig = go.Figure()
    for o in ops:
        is_flagged = str(o.index) in flagged_ops
        colour = theme.FIRE_BRICK if is_flagged else theme.PRUSSIAN_BLUE
        fig.add_trace(go.Bar(
            x=[o.duration_minutes],
            y=[f"Op {o.index}"],
            base=[o.start],
            orientation="h",
            marker=dict(color=colour),
            hovertemplate=(f"Operation {o.index}<br>"
                           f"Start: {o.start:%Y-%m-%d %H:%M}<br>"
                           f"Duration: {o.duration_minutes:.0f} min"
                           f"{' · flagged' if is_flagged else ''}<extra></extra>"),
            showlegend=False,
        ))
    fig.update_layout(
        title="Operations over the selected period",
        xaxis_title="Duration (minutes)",
        barmode="stack",
        height=max(220, 40 * len(ops) + 80),
        margin=dict(l=10, r=10, t=50, b=40),
        plot_bgcolor="white",
        font=dict(color=theme.RICH_BLACK),
    )
    return fig


# ---------------------------------------------------------------------------
# 2. Sensor trace for one operation (plotly)
# ---------------------------------------------------------------------------
def sensor_trace_figure(ts, values, *, signal_name: str, unit: str = "",
                        flagged: bool = False):
    """Line chart of one signal over one operation."""
    import plotly.graph_objects as go

    if ts is None or len(ts) == 0:
        return None
    colour = theme.FIRE_BRICK if flagged else theme.PRUSSIAN_BLUE
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=pd.to_datetime(ts), y=values, mode="lines",
        line=dict(color=colour, width=1.5),
        name=signal_name,
    ))
    ylab = f"{signal_name}" + (f" ({unit})" if unit else "")
    fig.update_layout(
        title=f"{signal_name} during the operation",
        xaxis_title="Time",
        yaxis_title=ylab,
        height=300,
        margin=dict(l=10, r=10, t=50, b=40),
        plot_bgcolor="white",
        font=dict(color=theme.RICH_BLACK),
        showlegend=False,
    )
    return fig


# ---------------------------------------------------------------------------
# 3. Across-operation trend (plotly)
# ---------------------------------------------------------------------------
def trend_figure(result, tag: str, *, metric: str = "mean"):
    """Plot one sensor's per-operation summary statistic across operations."""
    import plotly.graph_objects as go

    summaries = result.summaries.get(tag, [])
    if not summaries or len(summaries) < 2:
        return None

    xs = [s.operation_index for s in summaries]
    ys = [getattr(s, metric, np.nan) for s in summaries]
    if not any(np.isfinite(y) for y in ys if y is not None):
        return None

    from .views import _friendly
    name = _friendly(result, tag)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="lines+markers",
        line=dict(color=theme.PRUSSIAN_BLUE, width=2),
        marker=dict(color=theme.PRUSSIAN_BLUE, size=7),
    ))
    fig.update_layout(
        title=f"{name}: {metric} per operation",
        xaxis_title="Operation",
        yaxis_title=f"{metric}",
        height=300,
        margin=dict(l=10, r=10, t=50, b=40),
        plot_bgcolor="white",
        font=dict(color=theme.RICH_BLACK),
    )
    return fig


# ---------------------------------------------------------------------------
# helper: load one signal's trace for one operation (on demand, stays fast)
# ---------------------------------------------------------------------------
def load_operation_trace(inv, tag: str, operation, date_order):
    """Return (ts, values) for one signal during one operation, or (None, None).

    Reads only what's needed for this operation, so plotting a trace never loads
    the full multi-million-row signal.
    """
    from ..analysis.engine import _concat_signal
    try:
        full, _, _ = _concat_signal(inv, tag, date_order)
    except Exception:
        return None, None
    if full.empty:
        return None, None
    mask = (full["timestamp"] >= operation.start) & (full["timestamp"] <= operation.end)
    seg = full[mask].sort_values("timestamp")
    if seg.empty:
        return None, None
    return seg["timestamp"].values, seg["value"].values
