"""
PDF report generation for the ballast-health tool.

Produces a polished, branded (ERMATECH GROUP) report for ONE ship over the selected
period, written for a ship engineer: technical and concrete, leading with the
things that need attention, and honest about uncertainty (proven vs inferred vs
assumed, insufficient-data caveats, excluded dead channels).

Uses reportlab (Platypus) for layout and matplotlib for the embedded static
charts. The same three graphs as the app: operation timeline, sensor traces for
flagged operations, and across-operation trends.
"""

from __future__ import annotations

import io
import os
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm, mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
    PageBreak, KeepTogether, HRFlowable,
)

from . import theme
from ..analysis.signal_reference import spec_for_tag
from ..analysis.signal_names import map_signal_name


# --- palette as reportlab colours -------------------------------------------
PRUSSIAN = colors.HexColor(theme.PRUSSIAN_BLUE)
FIREBRICK = colors.HexColor(theme.FIRE_BRICK)
AMBER = colors.HexColor(theme.AMBER)
DIMGRAY = colors.HexColor(theme.DIM_GRAY)
SMOKE = colors.HexColor(theme.WHITE_SMOKE)
RICHBLACK = colors.HexColor(theme.RICH_BLACK)
GREEN = colors.HexColor(theme.GREEN_OK)


def _styles():
    ss = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle("title", parent=ss["Title"], fontSize=24,
                                 textColor=colors.white, leading=28, spaceAfter=4),
        "subtitle": ParagraphStyle("subtitle", parent=ss["Normal"], fontSize=11,
                                    textColor=colors.white, leading=15),
        "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontSize=15,
                             textColor=PRUSSIAN, spaceBefore=14, spaceAfter=6),
        "h3": ParagraphStyle("h3", parent=ss["Heading3"], fontSize=12,
                             textColor=PRUSSIAN, spaceBefore=8, spaceAfter=4),
        "body": ParagraphStyle("body", parent=ss["Normal"], fontSize=9.5,
                               textColor=RICHBLACK, leading=14),
        "small": ParagraphStyle("small", parent=ss["Normal"], fontSize=8,
                                textColor=DIMGRAY, leading=11),
        "finding_title": ParagraphStyle("ft", parent=ss["Normal"], fontSize=10,
                                         textColor=RICHBLACK, leading=13,
                                         fontName="Helvetica-Bold"),
        "interp": ParagraphStyle("interp", parent=ss["Normal"], fontSize=9,
                                 textColor=colors.HexColor("#333333"), leading=12),
    }
    return styles


def _status_colour(status: str):
    return colors.HexColor(theme.status_colour(status))


def _hx(c) -> str:
    """reportlab Color -> '#rrggbb' string for use in <font color=...> tags."""
    return "#" + c.hexval()[2:]


def _name(tag: str) -> str:
    """Friendly signal name, falling back to the raw tag if unmapped."""
    from ..analysis.signal_names import UNMAPPED_LABEL
    n = map_signal_name(tag)
    return tag if (not n or n == UNMAPPED_LABEL) else n


# ---------------------------------------------------------------------------
# matplotlib charts (static, for embedding)
# ---------------------------------------------------------------------------
def _fig_to_image(fig, width_cm: float) -> Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    img = Image(buf)
    # scale to requested width, preserve aspect
    aspect = img.imageHeight / img.imageWidth
    img.drawWidth = width_cm * cm
    img.drawHeight = width_cm * cm * aspect
    return img


def _timeline_chart(result, width_cm=16):
    ops = result.operations
    if not ops:
        return None
    df = result.interpreted_findings
    flagged = set()
    if df is not None and not df.empty:
        f = df[df["status"].isin(["likely_fault", "signal_loss", "suspicious"])]
        flagged = set(str(o) for o in f["operation"].unique())

    fig, ax = plt.subplots(figsize=(8, max(2.2, 0.4 * len(ops) + 0.8)))
    for i, o in enumerate(ops):
        c = theme.FIRE_BRICK if str(o.index) in flagged else theme.PRUSSIAN_BLUE
        ax.barh(i, o.duration_minutes, left=mdates.date2num(o.start),
                color=c, height=0.6)
    ax.set_yticks(range(len(ops)))
    ax.set_yticklabels([f"Op {o.index}" for o in ops], fontsize=8)
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.set_xlabel("Time / duration (bar length ∝ minutes)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title("Operations over the selected period", fontsize=10,
                 color=theme.PRUSSIAN_BLUE, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return _fig_to_image(fig, width_cm)


def _trace_chart(ts, vals, signal_name, unit, flagged, width_cm=15):
    if ts is None or len(ts) == 0:
        return None
    c = theme.FIRE_BRICK if flagged else theme.PRUSSIAN_BLUE
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    ax.plot(pd.to_datetime(ts), vals, color=c, linewidth=1.2)
    ax.set_title(f"{signal_name} during the operation", fontsize=9.5,
                 color=theme.PRUSSIAN_BLUE, fontweight="bold")
    ax.set_ylabel(f"{signal_name}" + (f" ({unit})" if unit else ""), fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.tick_params(labelsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    return _fig_to_image(fig, width_cm)


def _trend_chart(result, tag, width_cm=15):
    summaries = result.summaries.get(tag, [])
    if len(summaries) < 3:
        return None
    xs = [s.operation_index for s in summaries]
    ys = [s.mean for s in summaries]
    if not any(np.isfinite(y) for y in ys if y is not None):
        return None
    name = _name(tag)
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    ax.plot(xs, ys, color=theme.PRUSSIAN_BLUE, linewidth=1.8, marker="o", markersize=4)
    ax.set_title(f"{name}: average per operation", fontsize=9.5,
                 color=theme.PRUSSIAN_BLUE, fontweight="bold")
    ax.set_xlabel("Operation", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    return _fig_to_image(fig, width_cm)


# ---------------------------------------------------------------------------
# header / footer chrome
# ---------------------------------------------------------------------------
def _make_header_footer(ship_name):
    def _hf(canvas, doc):
        canvas.saveState()
        w, h = A4
        # footer line
        canvas.setStrokeColor(PRUSSIAN)
        canvas.setLineWidth(0.5)
        canvas.line(2 * cm, 1.3 * cm, w - 2 * cm, 1.3 * cm)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(DIMGRAY)
        canvas.drawString(2 * cm, 1.0 * cm,
                          f"ERMATECH GROUP · BWTS Health Analysis · {ship_name}")
        canvas.drawRightString(w - 2 * cm, 1.0 * cm, f"Page {doc.page}")
        canvas.restoreState()
    return _hf


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------
def build_report(result, *, inv=None, date_order=None,
                 output_path: Optional[str] = None) -> bytes:
    """
    Build the PDF report for a ship's AnalysisResult. Returns the PDF bytes (and
    writes to output_path if given).
    """
    styles = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm,
        topMargin=1.6 * cm, bottomMargin=1.8 * cm,
        title=f"BWTS Health Report - {result.dataset}",
    )
    story = []
    ship = result.dataset

    # ---------- logo + cover band ----------
    logo_flow = _cover_logo()
    if logo_flow is not None:
        story.append(logo_flow)
        story.append(Spacer(1, 8))
    story.append(_cover_band(result, styles))
    story.append(Spacer(1, 10))

    # ---------- health summary ----------
    story += _summary_section(result, styles)

    # ---------- data-quality / honesty notes ----------
    story += _caveats_section(result, styles)

    # ---------- findings ----------
    story += _findings_section(result, styles)

    # ---------- graphs ----------
    story += _graphs_section(result, inv, date_order, styles)

    # ---------- alarms ----------
    story += _alarms_section(result, styles)

    # ---------- sensor health ----------
    story += _sensor_health_section(result, styles)

    hf = _make_header_footer(ship)
    doc.build(story, onFirstPage=hf, onLaterPages=hf)

    pdf = buf.getvalue()
    if output_path:
        with open(output_path, "wb") as f:
            f.write(pdf)
    return pdf


def _cover_logo():
    """The full ERMATECH GROUP logo, right-aligned, for the report cover."""
    path = theme.logo_path()
    if not os.path.exists(path):
        return None
    try:
        img = Image(path)
        aspect = img.imageHeight / img.imageWidth
        img.drawWidth = 5.6 * cm
        img.drawHeight = 5.6 * cm * aspect
        img.hAlign = "RIGHT"
        return img
    except Exception:
        return None


def _cover_band(result, styles):
    ship = result.dataset
    ops = result.operations
    if ops:
        lo = min(o.start for o in ops)
        hi = max(o.end for o in ops)
        period = f"{lo:%d %b %Y} – {hi:%d %b %Y}"
    else:
        period = "no operations in period"
    generated = datetime.now(timezone.utc).strftime("%d %b %Y %H:%M UTC")

    band = Table(
        [[Paragraph("Ballast Water Treatment System", styles["subtitle"])],
         [Paragraph("Health Analysis Report", styles["title"])],
         [Paragraph(f"Vessel: <b>{ship}</b>", styles["subtitle"])],
         [Paragraph(f"Period analysed: {period}", styles["subtitle"])],
         [Paragraph(f"Generated: {generated} · ERMATECH GROUP", styles["subtitle"])]],
        colWidths=[17 * cm],
    )
    band.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PRUSSIAN),
        ("LEFTPADDING", (0, 0), (-1, -1), 18),
        ("RIGHTPADDING", (0, 0), (-1, -1), 18),
        ("TOPPADDING", (0, 0), (0, 0), 16),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 14),
        ("TOPPADDING", (0, 1), (-1, -1), 2),
    ]))
    return band


def _summary_section(result, styles):
    out = [Paragraph("Health summary", styles["h2"])]
    df = result.interpreted_findings
    n_high = n_med = 0
    if df is not None and not df.empty:
        n_high = int(df["status"].isin(["likely_fault", "signal_loss"]).sum())
        n_med = int((df["status"] == "suspicious").sum())
    n_ops = len(result.operations)
    n_live = len(result.live_channels)
    n_excl = len(result.excluded_channels)
    crit_alarms = 0
    if result.alarms is not None and not result.alarms.empty:
        crit_alarms = int((result.alarms["severity"] == "Critical").sum())

    # metric cards row
    cards = [
        ("Operations", str(n_ops), PRUSSIAN),
        ("Live sensors", str(n_live), PRUSSIAN),
        ("Needs attention", str(n_high), FIREBRICK if n_high else DIMGRAY),
        ("To review", str(n_med), AMBER if n_med else DIMGRAY),
        ("Critical alarms", str(crit_alarms), FIREBRICK if crit_alarms else DIMGRAY),
    ]
    row = []
    for label, val, col in cards:
        cell = Table([[Paragraph(f'<font color="{_hx(col)}" size="18"><b>{val}</b></font>', styles["body"])],
                      [Paragraph(label, styles["small"])]], colWidths=[3.2 * cm])
        cell.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.white),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor(theme.BORDER)),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        row.append(cell)
    grid = Table([row], colWidths=[3.4 * cm] * len(cards))
    grid.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0),
                              ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    out.append(grid)
    out.append(Spacer(1, 8))

    # honest verdict sentence
    verdict = _verdict_text(result, n_high, n_med, crit_alarms)
    out.append(Paragraph(verdict, styles["body"]))
    return out


def _verdict_text(result, n_high, n_med, crit_alarms):
    parts = []
    n_ops = len(result.operations)
    parts.append(f"Across {n_ops} operation(s) in this period, ")
    if n_high == 0 and crit_alarms == 0:
        parts.append("no high-severity faults or critical alarms were identified. ")
    else:
        bits = []
        if n_high:
            bits.append(f"{n_high} finding(s) need attention")
        if crit_alarms:
            bits.append(f"{crit_alarms} critical alarm(s) were logged")
        parts.append(", ".join(bits) + ". ")
    if n_med:
        parts.append(f"A further {n_med} item(s) are flagged for review. ")
    if result.signal_loss_findings:
        parts.append(f"{len(result.signal_loss_findings)} signal-loss "
                     f"(broken-wire) pattern(s) were detected. ")
    parts.append("Details follow; this is decision-support, not a final verdict — "
                 "each item should be confirmed against the equipment.")
    return "".join(parts)


def _caveats_section(result, styles):
    out = []
    notes = []
    # date-format honesty
    dfr = result.date_format
    if dfr is not None:
        if dfr.decision.value in ("inferred",):
            notes.append("Date format was <b>inferred</b> from how the date fields "
                         "vary, not proven by an unambiguous date — the operation "
                         "timing is very likely correct but not certain.")
        elif dfr.decision.value in ("assumed", "ambiguous"):
            notes.append("Date format could not be confirmed from the data and was "
                         "<b>assumed</b> — if operation timing looks wrong, the "
                         "date format may need to be set manually.")
    # insufficient data
    if result.insufficient_data:
        notes.append(result.insufficient_reason)
    # excluded dead channels
    if result.excluded_channels:
        n = len(result.excluded_channels)
        notes.append(f"{n} sensor channel(s) were excluded as structurally dead "
                     f"(unpopulated or permanently disconnected) and are not "
                     f"analysed — this is normal for these systems.")
    if not notes:
        return out
    out.append(Paragraph("Data-quality notes", styles["h3"]))
    for n in notes:
        out.append(Paragraph(f"• {n}", styles["small"]))
    out.append(Spacer(1, 4))
    return out


def _findings_section(result, styles):
    out = [Paragraph("Findings", styles["h2"])]
    df = result.interpreted_findings
    if df is None or df.empty:
        out.append(Paragraph("No findings to report for this period.", styles["body"]))
        return out

    # order: signal_loss & likely_fault first, then suspicious, then the rest
    order = {"signal_loss": 0, "likely_fault": 1, "suspicious": 2,
             "benign_explained": 3, "insufficient_data": 4, "expected": 5}
    view = df.copy()
    view["_o"] = view["status"].map(lambda s: order.get(s, 9))
    view = view.sort_values(["_o", "severity"], ascending=[True, False])

    # only show the meaningful ones in the report body (benign explained are
    # summarised, not listed one by one, to keep it concise)
    headline = view[view["status"].isin(["signal_loss", "likely_fault", "suspicious"])]
    benign = view[view["status"] == "benign_explained"]

    if headline.empty:
        out.append(Paragraph("No findings require attention or review in this "
                             "period.", styles["body"]))
    for _, r in headline.head(40).iterrows():
        out.append(_finding_flowable(r, styles))

    if not benign.empty:
        out.append(Spacer(1, 4))
        out.append(Paragraph(
            f"A further {len(benign)} finding(s) were flagged by the detectors but "
            f"explained by context (sensor normally stable, common-mode "
            f"disturbance, environment-sensitive, etc.) and are not listed "
            f"individually.", styles["small"]))
    return out


def _finding_flowable(r, styles):
    status = r.get("status", "")
    col = _status_colour(status)
    label = theme.status_label(status)
    signal = str(r.get("signal", ""))
    detector = str(r.get("detector", ""))
    op = str(r.get("operation", ""))
    sev = r.get("severity", 0.0)
    interp = str(r.get("interpretation", ""))
    corro = " · corroborated by alarm" if r.get("corroborated") else ""

    head = Table(
        [[Paragraph(signal, styles["finding_title"]),
          Paragraph(f'<font color="{_hx(col)}"><b>{label.upper()}</b></font>',
                    styles["small"])]],
        colWidths=[12.5 * cm, 4.5 * cm],
    )
    head.setStyle(TableStyle([
        ("ALIGN", (1, 0), (1, 0), "RIGHT"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
    ]))
    meta = Paragraph(f"{detector} · operation {op} · severity {sev:.2f}{corro}",
                     styles["small"])
    body = Paragraph(interp, styles["interp"])

    block = Table([[head], [meta], [body]], colWidths=[17 * cm])
    block.setStyle(TableStyle([
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (0, 0), 6),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 6),
        ("BACKGROUND", (0, 0), (-1, -1), colors.white),
        ("LINEBEFORE", (0, 0), (0, -1), 3, col),
        ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor(theme.BORDER)),
    ]))
    return KeepTogether([block, Spacer(1, 5)])


def _graphs_section(result, inv, date_order, styles):
    out = [PageBreak(), Paragraph("Graphs", styles["h2"])]

    # 1. timeline
    img = _timeline_chart(result)
    if img is not None:
        out.append(img)
        out.append(Paragraph("Each bar is one operation; red bars were flagged "
                             "for review.", styles["small"]))
        out.append(Spacer(1, 8))

    # 2. traces for flagged operations (up to a few, to keep it concise)
    if inv is not None and date_order is not None:
        out += _flagged_traces(result, inv, date_order, styles)

    # 3. a trend if a clear one exists
    trend_tags = [t for t, s in result.summaries.items() if len(s) >= 3]
    # pick the trend with the largest relative change (most informative)
    best = _most_informative_trend(result, trend_tags)
    if best is not None:
        img = _trend_chart(result, best)
        if img is not None:
            out.append(Paragraph("Trend across operations", styles["h3"]))
            out.append(img)
            out.append(Paragraph("A rising or falling trend across operations can "
                                 "indicate gradual change (for example a clogging "
                                 "filter).", styles["small"]))
    return out


def _flagged_traces(result, inv, date_order, styles, max_traces=3):
    from .charts import load_operation_trace
    out = []
    df = result.interpreted_findings
    if df is None or df.empty:
        return out
    focus = df[df["status"].isin(["signal_loss", "likely_fault", "suspicious"])]
    focus = focus.sort_values("severity", ascending=False)
    seen = set()
    shown = 0
    op_by_index = {str(o.index): o for o in result.operations}
    for _, r in focus.iterrows():
        if shown >= max_traces:
            break
        tag = r.get("tag")
        op_idx = str(r.get("operation"))
        key = (tag, op_idx)
        if key in seen or op_idx not in op_by_index:
            continue
        seen.add(key)
        op = op_by_index[op_idx]
        ts, vals = load_operation_trace(inv, tag, op, date_order)
        if ts is None or len(ts) == 0:
            continue
        unit = spec_for_tag(tag).unit or ""
        name = _name(tag)
        img = _trace_chart(ts, vals, name, unit, flagged=True)
        if img is not None:
            if shown == 0:
                out.append(Paragraph("Signals during flagged operations", styles["h3"]))
                out.append(Paragraph("The actual sensor readings for the operations "
                                     "that were flagged, so you can judge them "
                                     "directly.", styles["small"]))
                out.append(Spacer(1, 4))
            out.append(img)
            out.append(Paragraph(f"{name} — operation {op_idx} "
                                 f"({theme.status_label(r.get('status'))}).",
                                 styles["small"]))
            out.append(Spacer(1, 6))
            shown += 1
    return out


def _most_informative_trend(result, tags):
    """Pick the sensor whose per-operation average changes most (relative),
    as the single most worth-showing trend."""
    best_tag, best_score = None, 0.0
    for t in tags:
        summ = result.summaries.get(t, [])
        ys = [s.mean for s in summ if s.mean is not None and np.isfinite(s.mean)]
        if len(ys) < 3:
            continue
        rng = max(ys) - min(ys)
        denom = abs(np.median(ys)) + 1e-9
        score = rng / denom
        if score > best_score:
            best_tag, best_score = t, score
    # only return if the change is non-trivial
    return best_tag if best_score > 0.15 else None


def _alarms_section(result, styles):
    out = [Paragraph("Alarms", styles["h2"])]
    alarms = result.alarms
    if alarms is None or alarms.empty:
        out.append(Paragraph("No alarm log was found or parsed for this vessel.",
                             styles["body"]))
        return out
    crit = alarms[alarms["severity"] == "Critical"]
    noncrit = alarms[alarms["severity"] != "Critical"]

    out.append(Paragraph(f"<b>{len(crit)}</b> critical, <b>{len(noncrit)}</b> "
                         f"non-critical, <b>{len(alarms)}</b> total alarms were "
                         f"logged in this period.", styles["body"]))
    out.append(Spacer(1, 4))

    # one combined frequency table: Subsystem | Critical | Non-critical | Total
    crit_by = crit["subsystem"].value_counts()
    noncrit_by = noncrit["subsystem"].value_counts()
    subsystems = sorted(set(crit_by.index) | set(noncrit_by.index))
    body_rows = []
    for s in subsystems:
        c = int(crit_by.get(s, 0))
        nc = int(noncrit_by.get(s, 0))
        body_rows.append((str(s), c, nc, c + nc))
    # sort by total descending
    body_rows.sort(key=lambda r: r[3], reverse=True)

    rows = [["Subsystem", "Critical", "Non-critical", "Total"]]
    rows += [[s, str(c), str(nc), str(tot)] for (s, c, nc, tot) in body_rows]
    # overall total row
    rows.append(["TOTAL",
                 str(sum(r[1] for r in body_rows)),
                 str(sum(r[2] for r in body_rows)),
                 str(sum(r[3] for r in body_rows))])

    t = Table(rows, colWidths=[8.5 * cm, 2.8 * cm, 3.0 * cm, 2.2 * cm])
    style = _table_style(header_colour=PRUSSIAN)
    # emphasise the TOTAL row
    style.add("BACKGROUND", (0, len(rows) - 1), (-1, len(rows) - 1), SMOKE)
    style.add("FONTNAME", (0, len(rows) - 1), (-1, len(rows) - 1), "Helvetica-Bold")
    style.add("LINEABOVE", (0, len(rows) - 1), (-1, len(rows) - 1), 0.6, PRUSSIAN)
    t.setStyle(style)
    out.append(t)
    out.append(Spacer(1, 6))
    return out


def _sensor_health_section(result, styles):
    out = [Paragraph("Sensor health", styles["h2"])]
    summ = result.channel_health_summary or {}
    if summ:
        line = ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in summ.items())
        out.append(Paragraph(f"Channel classification: {line}.", styles["body"]))
    if result.signal_loss_findings:
        out.append(Paragraph("Signal-loss (broken-wire) findings", styles["h3"]))
        for slf in result.signal_loss_findings:
            out.append(Paragraph(f"• {slf.description}", styles["small"]))
    return out


def _table_style(header_colour=PRUSSIAN):
    return TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), header_colour),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SMOKE]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor(theme.BORDER)),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ])
