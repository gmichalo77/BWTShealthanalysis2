"""
Across-operation anomaly detectors.

Where within_operation.py looks *inside* one run, these compare a sensor's
behaviour *across* successive operations - the supervisor's central example:
pressure reading 2.5 bar in one operation, 5 in the next, 1.5 in the next, where
the run-to-run swing itself is the warning sign.

Two stages:
  1. Summarise each sensor within each operation into a small feature vector
     (mean, median, min, max, std, robust spread, trend slope, sample count).
     Several summaries are kept because "representative value" means different
     things for different sensors (a steady pressure -> mean; a fluctuating TRO
     -> median/spread; a valve -> min/max swing).
  2. Detectors operate on the per-operation summary series:
       * ``run_to_run_fluctuation`` : the chosen summary jumps around far more
         between operations than a stable system would (the 2.5/5/1.5 case).
       * ``drift``                  : a slow monotonic trend across operations
         (e.g. differential pressure creeping up = filter clogging).
       * ``level_shift``            : the operating level steps to a new plateau
         and stays there (a step change between operations, not noise).
       * ``valve_mismatch``         : valve feedback consistently fails to track
         command across operations (stuck/slow valve) - only when both command
         and feedback exist (older systems may have feedback only).

All thresholds are configurable; defaults are conservative to avoid over-eager
flagging of what may simply be different ballasting conditions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Sequence

import numpy as np

from .segmentation import Operation
from .signal_reference import SignalKind, classify_tag


# ---------------------------------------------------------------------------
# Per-operation summary
# ---------------------------------------------------------------------------

@dataclass
class OpSummary:
    """Summary of one sensor within one operation."""
    tag: str
    operation_index: int
    start: datetime
    end: datetime
    n: int
    mean: float
    median: float
    vmin: float
    vmax: float
    std: float
    robust_spread: float            # MAD-based
    slope_per_min: float            # linear trend within the op
    fault_fraction: float = 0.0     # fraction of in-op rows that were fault/loss

    @property
    def swing(self) -> float:
        return self.vmax - self.vmin


def summarize_sensor_in_op(
    tag: str,
    op: Operation,
    ts: np.ndarray,
    v: np.ndarray,
    fault_fraction: float = 0.0,
) -> Optional[OpSummary]:
    """Compute an :class:`OpSummary`; returns None if too few samples."""
    if v is None or v.size == 0:
        return None
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med)) * 1.4826)
    slope = _slope_per_minute(ts, v)
    return OpSummary(
        tag=tag, operation_index=op.index, start=op.start, end=op.end,
        n=int(v.size), mean=float(np.mean(v)), median=med,
        vmin=float(np.min(v)), vmax=float(np.max(v)), std=float(np.std(v)),
        robust_spread=mad, slope_per_min=slope, fault_fraction=fault_fraction,
    )


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class AcrossOpFinding:
    detector: str
    tag: str
    severity: float                 # 0..1
    description: str
    operation_indices: list[int] = field(default_factory=list)
    detail: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class AcrossOpConfig:
    min_operations: int = 3         # need at least this many ops to compare

    # which summary field to use as the per-op representative value, by kind
    summary_field_by_kind: dict = field(default_factory=lambda: {
        SignalKind.TRO: "median",          # fluctuates -> median
        SignalKind.FLOW_SWITCH: "median",
        SignalKind.VALVE: "mean",
    })
    default_summary_field: str = "mean"

    # run_to_run_fluctuation: flag if the spread of per-op values relative to
    # their own typical level exceeds this (coefficient-of-variation style).
    fluctuation_enabled: bool = True
    fluctuation_cv: float = 0.4     # std(op values)/|mean(op values)| threshold
    fluctuation_min_abs: float = 0.0

    # drift: monotonic trend across ops (Spearman-like fraction of monotone steps)
    drift_enabled: bool = True
    drift_monotone_frac: float = 0.8
    drift_min_total_change_frac: float = 0.3  # total change vs typical level

    # level_shift: a sustained change in level between two halves of the op series
    level_shift_enabled: bool = True
    level_shift_sigma: float = 3.0

    # valve_mismatch: mean |feedback-command| across ops exceeds this (in %)
    valve_mismatch_enabled: bool = True
    valve_mismatch_pct: float = 10.0


def _field(s: OpSummary, name: str) -> float:
    return {
        "mean": s.mean, "median": s.median, "min": s.vmin, "max": s.vmax,
        "std": s.std, "swing": s.swing, "robust_spread": s.robust_spread,
    }.get(name, s.mean)


def _summary_field_for(tag: str, cfg: AcrossOpConfig) -> str:
    return cfg.summary_field_by_kind.get(classify_tag(tag), cfg.default_summary_field)


# ---------------------------------------------------------------------------
# Detectors over the per-operation summary series
# ---------------------------------------------------------------------------

def detect_run_to_run_fluctuation(
    tag: str, summaries: Sequence[OpSummary], cfg: AcrossOpConfig
) -> list[AcrossOpFinding]:
    if not cfg.fluctuation_enabled or len(summaries) < cfg.min_operations:
        return []
    field_name = _summary_field_for(tag, cfg)
    vals = np.array([_field(s, field_name) for s in summaries], dtype=float)
    if vals.size < cfg.min_operations:
        return []
    level = np.abs(np.mean(vals))
    if level < 1e-9:
        # near-zero level: use absolute std instead
        cv = np.std(vals)
        if cv <= cfg.fluctuation_min_abs:
            return []
        sev = min(1.0, cv)
    else:
        cv = float(np.std(vals) / level)
        if cv < cfg.fluctuation_cv:
            return []
        sev = min(1.0, cv / (cfg.fluctuation_cv * 2))
    return [AcrossOpFinding(
        "run_to_run_fluctuation", tag, severity=sev,
        description=(f"{tag} {field_name} varies strongly across operations "
                     f"(CV={cv:.2f}): " +
                     ", ".join(f"{x:.2f}" for x in vals[:8]) +
                     ("..." if vals.size > 8 else "")),
        operation_indices=[s.operation_index for s in summaries],
        detail={"field": field_name, "cv": cv, "values": vals.tolist()},
    )]


def detect_drift(
    tag: str, summaries: Sequence[OpSummary], cfg: AcrossOpConfig
) -> list[AcrossOpFinding]:
    if not cfg.drift_enabled or len(summaries) < cfg.min_operations:
        return []
    field_name = _summary_field_for(tag, cfg)
    vals = np.array([_field(s, field_name) for s in summaries], dtype=float)
    d = np.diff(vals)
    if d.size == 0:
        return []
    pos = np.mean(d > 0)
    neg = np.mean(d < 0)
    monotone = max(pos, neg)
    total_change = vals[-1] - vals[0]
    level = np.abs(np.mean(vals)) + 1e-9
    change_frac = abs(total_change) / level
    if monotone >= cfg.drift_monotone_frac and change_frac >= cfg.drift_min_total_change_frac:
        sev = min(1.0, monotone * change_frac)
        direction = "increasing" if total_change > 0 else "decreasing"
        return [AcrossOpFinding(
            "drift", tag, severity=sev,
            description=(f"{tag} {field_name} steadily {direction} across "
                         f"operations ({vals[0]:.2f} -> {vals[-1]:.2f})"),
            operation_indices=[s.operation_index for s in summaries],
            detail={"field": field_name, "from": float(vals[0]),
                    "to": float(vals[-1]), "monotone_frac": float(monotone)},
        )]
    return []


def detect_level_shift(
    tag: str, summaries: Sequence[OpSummary], cfg: AcrossOpConfig
) -> list[AcrossOpFinding]:
    if not cfg.level_shift_enabled or len(summaries) < max(4, cfg.min_operations):
        return []
    field_name = _summary_field_for(tag, cfg)
    vals = np.array([_field(s, field_name) for s in summaries], dtype=float)
    # find the split that best separates two levels (max abs mean difference
    # normalised by pooled spread)
    best = None
    for k in range(2, vals.size - 1):
        a, b = vals[:k], vals[k:]
        pooled = np.sqrt((np.var(a) + np.var(b)) / 2) + 1e-9
        z = abs(np.mean(a) - np.mean(b)) / pooled
        if best is None or z > best[1]:
            best = (k, z)
    if best and best[1] >= cfg.level_shift_sigma:
        k, z = best
        return [AcrossOpFinding(
            "level_shift", tag, severity=min(1.0, z / (cfg.level_shift_sigma * 2)),
            description=(f"{tag} {field_name} shifts level after operation "
                         f"{summaries[k-1].operation_index} "
                         f"({np.mean(vals[:k]):.2f} -> {np.mean(vals[k:]):.2f})"),
            operation_indices=[s.operation_index for s in summaries],
            detail={"field": field_name, "split_index": int(k), "z": float(z)},
        )]
    return []


def detect_valve_mismatch(
    cmd_summaries: Sequence[OpSummary],
    fb_summaries: Sequence[OpSummary],
    cfg: AcrossOpConfig,
    tag_label: str,
) -> list[AcrossOpFinding]:
    """Compare valve command vs feedback per operation (both must exist)."""
    if not cfg.valve_mismatch_enabled:
        return []
    cmd_by_op = {s.operation_index: s for s in cmd_summaries}
    fb_by_op = {s.operation_index: s for s in fb_summaries}
    common = sorted(set(cmd_by_op) & set(fb_by_op))
    if len(common) < cfg.min_operations:
        return []
    diffs = np.array([abs(cmd_by_op[i].mean - fb_by_op[i].mean) for i in common])
    mean_diff = float(np.mean(diffs))
    if mean_diff >= cfg.valve_mismatch_pct:
        return [AcrossOpFinding(
            "valve_mismatch", tag_label, severity=min(1.0, mean_diff / 50.0),
            description=(f"{tag_label}: feedback deviates from command by "
                         f"{mean_diff:.1f}% on average across operations "
                         f"(possible stuck/slow valve)"),
            operation_indices=common,
            detail={"mean_abs_diff_pct": mean_diff},
        )]
    return []


ALL_ACROSS_OP_DETECTORS = (
    detect_run_to_run_fluctuation,
    detect_drift,
    detect_level_shift,
)


def analyze_summaries(
    tag: str, summaries: Sequence[OpSummary], cfg: Optional[AcrossOpConfig] = None
) -> list[AcrossOpFinding]:
    """Run all single-signal across-operation detectors for one sensor."""
    cfg = cfg or AcrossOpConfig()
    out: list[AcrossOpFinding] = []
    if len(summaries) < cfg.min_operations:
        return out
    for det in ALL_ACROSS_OP_DETECTORS:
        try:
            out.extend(det(tag, summaries, cfg))
        except Exception:
            continue
    return out


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _slope_per_minute(ts: np.ndarray, v: np.ndarray) -> float:
    if v.size < 2:
        return 0.0
    try:
        t = ts.astype("datetime64[s]").astype("int64").astype(float)
    except Exception:
        t = np.arange(v.size, dtype=float) * 60.0
    t = (t - t[0]) / 60.0  # minutes from start
    if np.all(t == t[0]):
        return 0.0
    # least squares slope
    A = np.vstack([t, np.ones_like(t)]).T
    slope, _ = np.linalg.lstsq(A, v, rcond=None)[0]
    return float(slope)
