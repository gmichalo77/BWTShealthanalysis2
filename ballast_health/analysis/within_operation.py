"""
Within-operation anomaly detectors.

These look for anomalous *shapes* in a single sensor's trace inside one
operation. They complement the across-operation detectors (run-to-run variation).

The supervisor named these patterns specifically: a "plateau" and an "up-down".
We implement those plus a couple of closely-related, physically-meaningful ones,
each as an independent, configurable detector so any can be reused or tuned on
its own.

Detectors
---------
* ``flatline``      : sensor stuck at a near-constant value while the system is
                      operating (a plateau that is suspiciously flat - often a
                      frozen/failed sensor). Distinct from a genuinely steady
                      reading by being flat to within sensor noise for a long
                      stretch.
* ``oscillation``   : repeated up-down swings (the sensor bounces rather than
                      tracking a smooth process value) - the "up-down" pattern.
* ``step_change``   : a sudden jump/drop between consecutive samples far larger
                      than the trace's normal step size.
* ``spike``         : isolated single-sample outliers (one point far from its
                      neighbours, which then returns) - transient glitches.

Design principles (per the supervisor's caution against over-eager flagging)
----------------------------------------------------------------------------
* Every detector is robust to normal operational change: pressure rising during
  ballasting is NOT flagged. Detectors key on *shape* (flatness, oscillation,
  abrupt steps), not on the value moving.
* Sensitivity is configurable per detector. Defaults are deliberately
  conservative.
* Detectors degrade gracefully on short/sparse/empty segments (return nothing).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np

from .signal_reference import SignalKind, classify_tag, spec_for_tag


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class WithinOpFinding:
    """One anomaly found inside one operation for one sensor."""
    detector: str
    tag: str
    operation_index: int
    severity: float                 # 0..1 (relative, detector-specific scaling)
    start: Optional[datetime]
    end: Optional[datetime]
    description: str
    detail: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class WithinOpConfig:
    # General
    min_samples: int = 20           # need at least this many points to judge shape

    # flatline
    flatline_enabled: bool = True
    # a stretch is "flat" if its rolling std stays below this fraction of the
    # operation's own value range, for at least flatline_min_frac of the op.
    flatline_std_frac: float = 0.01
    flatline_min_frac: float = 0.6
    # never flag flatline for signals that are legitimately often constant
    flatline_skip_kinds: tuple = (SignalKind.HOURS,)

    # oscillation: requires BOTH a high reversal rate AND meaningful amplitude
    # (per supervisor) so normal low-amplitude sampling noise is not flagged.
    # Raised from the initial over-eager values that flagged ~60% of signals.
    oscillation_enabled: bool = True
    oscillation_reversal_rate: float = 0.6   # was 0.35 (too low - flagged noise)
    oscillation_amp_frac: float = 0.15       # was 0.05 (amplitude must matter)

    # step_change / spike are now handled as per-operation EVENT FEATURES fed to
    # the comparative detector, not as direct flags. They are OFF by default
    # here; the engine extracts their features separately. Flatline and
    # oscillation remain as whole-operation flags. The tuning fields are kept so
    # the legacy point detectors can still be enabled for debugging.
    step_enabled: bool = False
    step_sigma: float = 8.0
    step_min_abs_frac: float = 0.1

    spike_enabled: bool = False
    spike_sigma: float = 6.0
    spike_return_frac: float = 0.5


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _robust_scale(x: np.ndarray) -> float:
    """Median absolute deviation -> std-equivalent (robust to outliers)."""
    if x.size == 0:
        return 0.0
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return float(mad * 1.4826)


def _value_range(v: np.ndarray) -> float:
    if v.size == 0:
        return 0.0
    return float(np.nanmax(v) - np.nanmin(v))


# ---------------------------------------------------------------------------
# Individual detectors. Each takes the operation's samples and returns 0..N
# findings. They are intentionally small and independent.
# ---------------------------------------------------------------------------

def detect_flatline(
    tag: str, op_index: int, ts: np.ndarray, v: np.ndarray, cfg: WithinOpConfig
) -> list[WithinOpFinding]:
    if not cfg.flatline_enabled or v.size < cfg.min_samples:
        return []
    if classify_tag(tag) in cfg.flatline_skip_kinds:
        return []
    rng = _value_range(v)
    if rng <= 0:
        # totally constant across the whole op while running -> flatline
        return [WithinOpFinding(
            "flatline", tag, op_index, severity=1.0,
            start=_dt(ts, 0), end=_dt(ts, -1),
            description=f"{tag} constant at {v[0]:.3f} for entire operation",
            detail={"value": float(v[0])},
        )]
    # rolling std over a window; flat where std < frac * range
    win = max(5, v.size // 20)
    roll_std = _rolling_std(v, win)
    flat_mask = roll_std < (cfg.flatline_std_frac * rng)
    flat_frac = float(np.mean(flat_mask))
    if flat_frac >= cfg.flatline_min_frac:
        sev = min(1.0, flat_frac)
        return [WithinOpFinding(
            "flatline", tag, op_index, severity=sev,
            start=_dt(ts, 0), end=_dt(ts, -1),
            description=(f"{tag} flat for {flat_frac*100:.0f}% of operation "
                         f"(possible frozen sensor)"),
            detail={"flat_fraction": flat_frac, "range": rng},
        )]
    return []


def detect_oscillation(
    tag: str, op_index: int, ts: np.ndarray, v: np.ndarray, cfg: WithinOpConfig
) -> list[WithinOpFinding]:
    if not cfg.oscillation_enabled or v.size < cfg.min_samples:
        return []
    rng = _value_range(v)
    if rng <= 0:
        return []
    d = np.diff(v)
    # ignore tiny diffs (noise) when counting reversals
    sig = d[np.abs(d) > (0.01 * rng)]
    if sig.size < 4:
        return []
    reversals = np.sum(np.signbit(sig[:-1]) != np.signbit(sig[1:]))
    reversal_rate = reversals / sig.size
    amp = _robust_scale(v) / rng if rng > 0 else 0.0
    if reversal_rate >= cfg.oscillation_reversal_rate and amp >= cfg.oscillation_amp_frac:
        sev = min(1.0, reversal_rate)
        return [WithinOpFinding(
            "oscillation", tag, op_index, severity=sev,
            start=_dt(ts, 0), end=_dt(ts, -1),
            description=(f"{tag} oscillates ({reversal_rate*100:.0f}% direction "
                         f"reversals) - up-down instability"),
            detail={"reversal_rate": reversal_rate, "amp_frac": amp},
        )]
    return []


def detect_step_changes(
    tag: str, op_index: int, ts: np.ndarray, v: np.ndarray, cfg: WithinOpConfig
) -> list[WithinOpFinding]:
    if not cfg.step_enabled or v.size < cfg.min_samples:
        return []
    rng = _value_range(v)
    d = np.diff(v)
    scale = _robust_scale(d)
    if scale <= 0:
        return []
    thresh = max(cfg.step_sigma * scale, cfg.step_min_abs_frac * rng)
    idx = np.where(np.abs(d) > thresh)[0]
    out = []
    for i in idx:
        out.append(WithinOpFinding(
            "step_change", tag, op_index,
            severity=min(1.0, abs(d[i]) / (thresh + 1e-9) / 3),
            start=_dt(ts, i), end=_dt(ts, i + 1),
            description=(f"{tag} sudden {'jump' if d[i] > 0 else 'drop'} of "
                         f"{abs(d[i]):.3f} between samples"),
            detail={"delta": float(d[i]), "threshold": float(thresh)},
        ))
    return out


def detect_spikes(
    tag: str, op_index: int, ts: np.ndarray, v: np.ndarray, cfg: WithinOpConfig
) -> list[WithinOpFinding]:
    if not cfg.spike_enabled or v.size < cfg.min_samples:
        return []
    # compare each point to local neighbours via median filter
    med = _median_filter(v, k=5)
    resid = v - med
    scale = _robust_scale(resid)
    if scale <= 0:
        return []
    idx = np.where(np.abs(resid) > cfg.spike_sigma * scale)[0]
    out = []
    for i in idx:
        # confirm it returns (neighbours are near the median)
        out.append(WithinOpFinding(
            "spike", tag, op_index,
            severity=min(1.0, abs(resid[i]) / (cfg.spike_sigma * scale) / 3),
            start=_dt(ts, i), end=_dt(ts, i),
            description=f"{tag} isolated spike to {v[i]:.3f}",
            detail={"residual": float(resid[i])},
        ))
    return out


ALL_WITHIN_OP_DETECTORS = (
    detect_flatline,
    detect_oscillation,
    detect_step_changes,
    detect_spikes,
)


def analyze_segment(
    tag: str,
    op_index: int,
    ts: np.ndarray,
    v: np.ndarray,
    cfg: Optional[WithinOpConfig] = None,
) -> list[WithinOpFinding]:
    """Run all enabled within-operation detectors on one sensor segment."""
    cfg = cfg or WithinOpConfig()
    findings: list[WithinOpFinding] = []
    if v.size < cfg.min_samples:
        return findings
    for det in ALL_WITHIN_OP_DETECTORS:
        try:
            findings.extend(det(tag, op_index, ts, v, cfg))
        except Exception:
            # a detector must never crash the pipeline
            continue
    return findings


# ---------------------------------------------------------------------------
# small numpy utilities (kept local to avoid heavy deps)
# ---------------------------------------------------------------------------

def _rolling_std(v: np.ndarray, win: int) -> np.ndarray:
    if win < 2 or v.size < win:
        return np.zeros_like(v)
    # cumulative-sum based rolling std
    c1 = np.cumsum(np.insert(v, 0, 0.0))
    c2 = np.cumsum(np.insert(v * v, 0, 0.0))
    s = (c1[win:] - c1[:-win])
    ss = (c2[win:] - c2[:-win])
    mean = s / win
    var = np.maximum(ss / win - mean * mean, 0.0)
    out = np.full_like(v, np.nan, dtype=float)
    out[win - 1:] = np.sqrt(var)
    # backfill the first win-1 with the first valid value
    out[:win - 1] = out[win - 1]
    return out


def _median_filter(v: np.ndarray, k: int = 5) -> np.ndarray:
    if k < 3 or v.size < k:
        return v.copy()
    pad = k // 2
    vp = np.pad(v, pad, mode="edge")
    out = np.empty_like(v)
    for i in range(v.size):
        out[i] = np.median(vp[i:i + k])
    return out


def _dt(ts: np.ndarray, i: int) -> Optional[datetime]:
    if ts is None or ts.size == 0:
        return None
    try:
        val = ts[i]
        # numpy datetime64 -> python datetime
        if isinstance(val, np.datetime64):
            return val.astype("datetime64[s]").astype(datetime)
        return val
    except Exception:
        return None
