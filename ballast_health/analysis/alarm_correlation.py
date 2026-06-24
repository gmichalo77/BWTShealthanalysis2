"""
Alarm correlation.

Ties the PLC alarm log to (a) detected operations and (b) the statistical
findings, so each operation's findings can be promoted, demoted, or flagged for
review based on independent evidence from the ship's own fault record.

This implements the supervisor's instruction: before treating a statistically
unusual operation as a fault (or dismissing it as a short-operation artifact),
check whether the ship logged alarms around it - and whether those alarms match
the subsystems of the flagged sensors.

Correlation verdict per operation
---------------------------------
  confirmed_by_alarm       : a critical alarm overlaps the operation AND its
                             subsystem matches at least one flagged sensor
  ambiguous_review         : critical alarm(s) present but subsystem does not
                             match the flagged sensors -> human review
  duration_artifact_likely : no alarms, the operation is a duration outlier, and
                             its findings are widespread/weak comparative ones
  no_alarm_support         : no alarms, but not clearly an artifact either
                             (findings keep their normal statistical severity)

Promotion / demotion ladder (applied to findings)
--------------------------------------------------
  matching critical alarm     -> promote comparative finding severity
  critical alarm, no match     -> keep medium / mark review
  no alarm + duration outlier + widespread weak comparative -> downgrade to info
  SIGNAL-LOSS / FLATLINE findings are NEVER downgraded by absence of alarms
     (a 4-20 mA broken-wire reading is a hard technical fault, per supervisor)
  otherwise                    -> keep normal statistical severity
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd

from .segmentation import Operation
from .signal_reference import SignalKind, classify_tag
from .alarm_parser import Subsystem


class Verdict(str, Enum):
    CONFIRMED_BY_ALARM = "confirmed_by_alarm"
    AMBIGUOUS_REVIEW = "ambiguous_review"
    DURATION_ARTIFACT_LIKELY = "duration_artifact_likely"
    NO_ALARM_SUPPORT = "no_alarm_support"


# Map a sensor SignalKind to the alarm Subsystem(s) it should match.
_KIND_TO_SUBSYSTEMS: dict[SignalKind, set] = {
    SignalKind.PRESSURE: {Subsystem.PRESSURE, Subsystem.DIFF_PRESSURE},
    SignalKind.DIFF_PRESSURE: {Subsystem.DIFF_PRESSURE, Subsystem.PRESSURE},
    SignalKind.TEMPERATURE: {Subsystem.TEMPERATURE},
    SignalKind.TRO: {Subsystem.TRO},
    SignalKind.CONDUCTIVITY: {Subsystem.TRO},  # conductivity relates to dosing/cell
    SignalKind.HYDROGEN: {Subsystem.HYDROGEN},
    SignalKind.VALVE: {Subsystem.VALVE},
    SignalKind.FLOW_METER: {Subsystem.FLOW},
    SignalKind.FLOW_SWITCH: {Subsystem.FLOW},
    SignalKind.VOLTAGE: {Subsystem.TRANSFORMER},
    SignalKind.CURRENT: {Subsystem.TRANSFORMER},
}


def subsystems_for_tag(tag: str) -> set:
    return _KIND_TO_SUBSYSTEMS.get(classify_tag(tag), set())


@dataclass
class OperationAlarmContext:
    """Alarm summary for one operation's correlation window."""
    operation_index: int
    n_critical: int = 0
    n_attention: int = 0
    critical_subsystems: set = field(default_factory=set)
    all_subsystems: set = field(default_factory=set)
    messages: list = field(default_factory=list)
    variables: list = field(default_factory=list)
    is_duration_outlier: bool = False
    verdict: Verdict = Verdict.NO_ALARM_SUPPORT
    matched_subsystems: set = field(default_factory=set)


@dataclass
class CorrelationConfig:
    window_before_minutes: float = 10.0
    window_after_minutes: float = 10.0
    # an operation is a duration outlier if its duration's robust z vs the other
    # operations exceeds this (absolute)
    duration_outlier_z: float = 2.0
    # "widespread" weak comparative findings: at least this many distinct signals
    # flagged in the operation for the duration-artifact verdict to apply
    widespread_signal_count: int = 5


def _duration_outlier_flags(ops: list[Operation], z_thresh: float) -> dict[int, bool]:
    """Mark operations whose duration is a robust-z outlier vs the others."""
    if len(ops) < 3:
        return {o.index: False for o in ops}
    durs = np.array([o.duration_minutes for o in ops], dtype=float)
    out = {}
    for i, o in enumerate(ops):
        others = np.delete(durs, i)
        med = np.median(others)
        mad = np.median(np.abs(others - med)) * 1.4826
        if mad <= 1e-9:
            # fallback to IQR then std
            q75, q25 = np.percentile(others, [75, 25])
            mad = (q75 - q25) / 1.349
            if mad <= 1e-9:
                mad = others.std() or 1.0
        z = abs(durs[i] - med) / mad
        out[o.index] = z >= z_thresh
    return out


def correlate_alarms_to_operations(
    operations: list[Operation],
    alarms_df: pd.DataFrame,
    flagged_signals_by_op: dict[int, set],
    *,
    config: Optional[CorrelationConfig] = None,
) -> dict[int, OperationAlarmContext]:
    """
    Build an :class:`OperationAlarmContext` for each operation.

    ``flagged_signals_by_op`` maps operation_index -> set of tags that the
    comparative detector flagged in that operation (used for subsystem matching
    and the 'widespread' test).
    """
    cfg = config or CorrelationConfig()
    outlier = _duration_outlier_flags(operations, cfg.duration_outlier_z)
    before = timedelta(minutes=cfg.window_before_minutes)
    after = timedelta(minutes=cfg.window_after_minutes)

    contexts: dict[int, OperationAlarmContext] = {}
    has_alarms = alarms_df is not None and not alarms_df.empty

    for op in operations:
        ctx = OperationAlarmContext(operation_index=op.index)
        ctx.is_duration_outlier = outlier.get(op.index, False)

        if has_alarms:
            w_start = op.start - before
            w_end = op.end + after
            mask = (alarms_df["timestamp"] >= w_start) & (alarms_df["timestamp"] <= w_end)
            win = alarms_df[mask]
            if not win.empty:
                crit = win[win["severity"] == "Critical"]
                att = win[win["severity"] == "Attention"]
                ctx.n_critical = int(len(crit))
                ctx.n_attention = int(len(att))
                ctx.critical_subsystems = set(crit["subsystem"].unique())
                ctx.all_subsystems = set(win["subsystem"].unique())
                ctx.messages = win["message"].tolist()[:20]
                ctx.variables = win["variable"].unique().tolist()[:20]

        # subsystem matching against flagged signals
        flagged = flagged_signals_by_op.get(op.index, set())
        flagged_subs = set()
        for tag in flagged:
            flagged_subs |= subsystems_for_tag(tag)
        ctx.matched_subsystems = ctx.critical_subsystems & flagged_subs

        # decide verdict
        ctx.verdict = _decide_verdict(ctx, flagged, cfg)
        contexts[op.index] = ctx

    return contexts


def _decide_verdict(
    ctx: OperationAlarmContext, flagged: set, cfg: CorrelationConfig
) -> Verdict:
    if ctx.n_critical > 0 and ctx.matched_subsystems:
        return Verdict.CONFIRMED_BY_ALARM
    if ctx.n_critical > 0:
        return Verdict.AMBIGUOUS_REVIEW
    # no critical alarms
    if (ctx.is_duration_outlier
            and len(flagged) >= cfg.widespread_signal_count):
        return Verdict.DURATION_ARTIFACT_LIKELY
    return Verdict.NO_ALARM_SUPPORT


# ---------------------------------------------------------------------------
# Applying the ladder to findings
# ---------------------------------------------------------------------------

# detectors whose findings must never be demoted by absence of alarms
_PROTECTED_DETECTORS = {"flatline"}           # signal-loss handled separately
# comparative findings are the demotable statistical ones
_DEMOTABLE_SCOPE = "operation"                 # comparative findings' scope


@dataclass
class AdjustedFinding:
    """A finding after alarm-aware severity adjustment."""
    scope: str
    detector: str
    signal: str
    tag: str
    operation: str
    severity: float
    original_severity: float
    verdict: str
    adjustment: str                # "promoted" | "demoted" | "unchanged"
    description: str
    confidence: str = ""


def apply_alarm_adjustments(
    findings_df: pd.DataFrame,
    contexts: dict[int, OperationAlarmContext],
    *,
    promote_factor: float = 1.0,     # promoted findings forced toward 1.0
    demote_cap: float = 0.25,        # demoted findings capped at this severity
) -> pd.DataFrame:
    """
    Adjust finding severities using the per-operation alarm verdicts.

    Rules:
      * comparative finding whose operation is confirmed_by_alarm AND whose
        signal subsystem matches -> promote (severity -> high)
      * comparative finding in a duration_artifact_likely operation -> demote to
        informational, UNLESS protected (flatline) or signal-loss
      * everything else unchanged
    Signal-loss findings (detector mentions 'signal' loss) and flatline are never
    demoted.
    """
    if findings_df is None or findings_df.empty:
        return findings_df

    rows = []
    for _, r in findings_df.iterrows():
        scope = r.get("scope", "")
        detector = r.get("detector", "")
        sev = float(r.get("severity", 0.0))
        orig = sev
        adjustment = "unchanged"
        verdict = ""

        # resolve the operation index (comparative findings have a single int)
        op_idx = _single_op_index(r.get("operation", ""))
        ctx = contexts.get(op_idx) if op_idx is not None else None
        if ctx is not None:
            verdict = ctx.verdict.value

        is_protected = detector in _PROTECTED_DETECTORS
        is_signal_loss = "signal" in str(detector).lower() and "loss" in str(detector).lower()

        if scope == _DEMOTABLE_SCOPE and ctx is not None:
            tag = r.get("tag", "")
            tag_subs = subsystems_for_tag(tag)
            matches = bool(tag_subs & ctx.critical_subsystems)

            if ctx.verdict is Verdict.CONFIRMED_BY_ALARM and matches:
                sev = min(1.0, max(sev, 0.85))
                adjustment = "promoted"
            elif ctx.verdict is Verdict.DURATION_ARTIFACT_LIKELY and not (is_protected or is_signal_loss):
                sev = min(sev, demote_cap)
                adjustment = "demoted"

        rows.append({
            "scope": scope,
            "detector": detector,
            "signal": r.get("signal", ""),
            "tag": r.get("tag", ""),
            "operation": r.get("operation", ""),
            "confidence": r.get("confidence", ""),
            "severity": round(sev, 3),
            "original_severity": round(orig, 3),
            "verdict": verdict,
            "adjustment": adjustment,
            "description": r.get("description", ""),
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("severity", ascending=False).reset_index(drop=True)
    return out


def _single_op_index(op_field) -> Optional[int]:
    """Extract a single operation index from a finding's operation field."""
    s = str(op_field).strip()
    if not s:
        return None
    # comparative/within-op findings carry a single integer
    if s.isdigit():
        return int(s)
    return None  # across-op findings span many ops -> not adjusted here


def flagged_signals_from_findings(findings_df: pd.DataFrame) -> dict[int, set]:
    """Build {operation_index: {tags}} from comparative findings for matching."""
    out: dict[int, set] = {}
    if findings_df is None or findings_df.empty:
        return out
    for _, r in findings_df.iterrows():
        if r.get("scope") != "operation":
            continue
        op_idx = _single_op_index(r.get("operation", ""))
        if op_idx is None:
            continue
        out.setdefault(op_idx, set()).add(r.get("tag", ""))
    return out
