"""
Per-operation event features.

Step and spike events are real but not individually anomalous (a single pressure
jump usually just reflects normal pump/valve activity). Instead of flagging each
one, we summarise a sensor's step/spike behaviour *within one operation* into a
small feature vector. The comparative detector (compare_operations.py) then
decides whether an operation's features are unusual relative to that sensor's
OTHER operations.

Features are DURATION-NORMALISED where it matters, because a long ballast
operation naturally accumulates more steps than a short top-up. Raw counts are
kept too (for display/explainability) but the comparison should prefer the
per-minute / rate forms.

Features per (sensor, operation)
--------------------------------
  n_steps            raw count of step events
  steps_per_min      n_steps / operation_minutes        (duration-normalised)
  max_step           largest single |delta|
  total_step_mag     sum of |delta| over step events
  total_mag_per_min  total_step_mag / operation_minutes (duration-normalised)
  n_large_steps      count of steps above this sensor's global large-step size
  large_steps_per_min                                    (duration-normalised)
  clustering         0..1 score: how clustered-in-time the steps are
  oscillation_score  reversal_rate * amplitude_fraction (0 unless both nonzero)
  osc_duration_frac  fraction of the operation spent oscillating
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np


@dataclass
class OperationEventFeatures:
    tag: str
    operation_index: int
    duration_min: float
    n_samples: int

    n_steps: int = 0
    steps_per_min: float = 0.0
    max_step: float = 0.0
    total_step_mag: float = 0.0
    total_mag_per_min: float = 0.0
    n_large_steps: int = 0
    large_steps_per_min: float = 0.0
    clustering: float = 0.0
    oscillation_score: float = 0.0
    osc_duration_frac: float = 0.0

    # carry the raw step indices/sizes for drill-down
    step_sizes: list = field(default_factory=list)

    def as_vector(self) -> dict:
        """The comparable feature dict (duration-normalised forms preferred)."""
        return {
            "steps_per_min": self.steps_per_min,
            "max_step": self.max_step,
            "total_mag_per_min": self.total_mag_per_min,
            "large_steps_per_min": self.large_steps_per_min,
            "clustering": self.clustering,
            "oscillation_score": self.oscillation_score,
            "osc_duration_frac": self.osc_duration_frac,
        }


@dataclass
class EventFeatureConfig:
    min_samples: int = 20
    # a "step" is a consecutive-sample delta exceeding step_sigma robust-sigmas
    # OR step_min_abs_frac of the operation's value range (whichever larger).
    step_sigma: float = 8.0
    step_min_abs_frac: float = 0.1
    # "large step" threshold as a fraction of the sensor's GLOBAL value range
    # (passed in), so it is comparable across operations.
    large_step_global_frac: float = 0.2
    # oscillation amplitude floor (fraction of range) below which osc score is 0
    osc_amp_floor_frac: float = 0.03


def _robust_scale(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return float(mad * 1.4826)


def extract_event_features(
    tag: str,
    operation_index: int,
    ts: np.ndarray,
    v: np.ndarray,
    duration_min: float,
    *,
    global_range: Optional[float] = None,
    cfg: Optional[EventFeatureConfig] = None,
) -> Optional[OperationEventFeatures]:
    """
    Compute event features for one sensor in one operation.

    ``global_range`` is the sensor's overall value range across all operations,
    used so the "large step" threshold is consistent between operations. If not
    given, the operation's own range is used (less comparable, but safe).
    """
    cfg = cfg or EventFeatureConfig()
    if v is None or v.size < cfg.min_samples:
        return None

    dur = max(duration_min, 1e-6)
    feat = OperationEventFeatures(
        tag=tag, operation_index=operation_index,
        duration_min=duration_min, n_samples=int(v.size),
    )

    rng = float(np.ptp(v))
    if rng <= 0:
        return feat  # constant in-op: no steps, zeroed features

    d = np.diff(v)
    ad = np.abs(d)
    scale = _robust_scale(d)
    step_thresh = max(cfg.step_sigma * scale, cfg.step_min_abs_frac * rng)

    step_mask = ad > step_thresh
    step_idx = np.where(step_mask)[0]
    step_sizes = ad[step_mask]

    feat.n_steps = int(step_idx.size)
    feat.steps_per_min = feat.n_steps / dur
    feat.max_step = float(ad.max()) if ad.size else 0.0
    feat.total_step_mag = float(step_sizes.sum())
    feat.total_mag_per_min = feat.total_step_mag / dur
    feat.step_sizes = step_sizes.tolist()

    # large steps relative to the sensor's GLOBAL range (comparable across ops)
    grange = global_range if (global_range and global_range > 0) else rng
    large_thresh = cfg.large_step_global_frac * grange
    feat.n_large_steps = int(np.sum(step_sizes > large_thresh))
    feat.large_steps_per_min = feat.n_large_steps / dur

    # clustering: are step times bunched? Compare the dispersion of step
    # positions against the uniform expectation. Score 0 (even) .. 1 (clustered).
    feat.clustering = _clustering_score(step_idx, v.size)

    # oscillation: reversal rate AND amplitude must both be meaningful
    feat.oscillation_score, feat.osc_duration_frac = _oscillation(
        d, rng, cfg.osc_amp_floor_frac
    )

    return feat


def _clustering_score(step_idx: np.ndarray, n: int) -> float:
    """
    0 if steps are spread evenly, →1 if they bunch together.

    Uses the coefficient of variation of gaps between consecutive step indices,
    squashed to 0..1. For a uniform (Poisson-like) spread CV≈1; clustered gaps
    have CV>1. We map CV via 1 - 1/(1+excess) where excess = max(0, CV-1).
    """
    if step_idx.size < 3:
        return 0.0
    gaps = np.diff(np.concatenate([[0], step_idx, [n - 1]])).astype(float)
    gaps = gaps[gaps > 0]
    if gaps.size < 2:
        return 0.0
    mean_g = gaps.mean()
    if mean_g <= 0:
        return 0.0
    cv = gaps.std() / mean_g
    excess = max(0.0, cv - 1.0)
    return float(1.0 - 1.0 / (1.0 + excess))


def _oscillation(d: np.ndarray, rng: float, amp_floor_frac: float) -> tuple:
    """
    Return (oscillation_score, osc_duration_frac).

    Score is nonzero only when the signal both reverses direction frequently AND
    swings with meaningful amplitude (per the supervisor's two-condition rule).
    """
    if d.size < 4 or rng <= 0:
        return 0.0, 0.0
    sig = d[np.abs(d) > (0.01 * rng)]
    if sig.size < 4:
        return 0.0, 0.0
    reversals = np.sum(np.signbit(sig[:-1]) != np.signbit(sig[1:]))
    reversal_rate = reversals / sig.size
    amp_frac = _robust_scale(d) / rng
    if amp_frac < amp_floor_frac:
        return 0.0, 0.0
    score = reversal_rate * min(1.0, amp_frac / amp_floor_frac) * amp_frac
    # duration fraction: share of samples participating in reversing motion
    osc_frac = sig.size / max(1, d.size)
    return float(reversal_rate * amp_frac), float(osc_frac if score > 0 else 0.0)
