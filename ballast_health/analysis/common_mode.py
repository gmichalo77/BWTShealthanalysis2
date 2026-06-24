"""
Common-mode disturbance detection.

A real single-sensor fault is usually LOCALIZED: one channel misbehaves while its
neighbours are fine. A vessel-motion / sloshing / process-wide disturbance is
COMMON-MODE: many hydraulic sensors (pressure, differential pressure, flow) move
together at the same time.

Because these datasets contain NO sea-state, roll, or weather channel, and are
sampled at ~5 s (too slow to resolve wave periods cleanly), we deliberately do
NOT build a "swell detector" or do spectral analysis. Instead we detect the
*pattern*: when several independent hydraulic signals oscillate/jump together
within an operation, a single-sensor-fault explanation is less likely, so the
severity of those individual findings is reduced and they are labelled as a
possible common-mode disturbance (which may be vessel motion, sloshing, or a
process-wide transient - we don't claim which).

This is honest: it says "this may be common-mode rather than a single-sensor
fault", never "this was caused by swell".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .sensor_expectations import is_hydraulic


@dataclass
class CommonModeConfig:
    # minimum number of distinct hydraulic signals that must show elevated
    # short-timescale movement in the same operation to call it common-mode
    min_signals: int = 3
    # ABSOLUTE intensity a hydraulic signal must exceed to "participate".
    # Intensity = oscillation_score + min(steps_per_min,5)/5, so it is on a
    # roughly 0..2 scale; a calm signal sits near 0, genuine movement is >~0.3.
    # An absolute (not percentile) threshold avoids the circular "top X% of this
    # operation's signals always qualify" trap.
    participation_intensity: float = 0.3
    # how much to reduce severity of findings explained by common-mode
    severity_damping: float = 0.5


@dataclass
class CommonModeResult:
    operation_index: int
    is_common_mode: bool
    participating_signals: list = field(default_factory=list)
    n_hydraulic_total: int = 0
    note: str = ""


def detect_common_mode(
    operation_index: int,
    hydraulic_intensities: dict[str, float],
    cfg: Optional[CommonModeConfig] = None,
) -> CommonModeResult:
    """
    Decide whether an operation shows a common-mode hydraulic disturbance.

    ``hydraulic_intensities`` maps tag -> a scalar "movement intensity" for that
    hydraulic signal in this operation (e.g. oscillation score or steps/min).
    We flag common-mode when enough hydraulic signals are simultaneously in the
    upper part of their intensity range.
    """
    cfg = cfg or CommonModeConfig()
    res = CommonModeResult(operation_index=operation_index, is_common_mode=False)
    res.n_hydraulic_total = len(hydraulic_intensities)
    if len(hydraulic_intensities) < cfg.min_signals:
        return res

    # absolute-threshold participation (avoids circular within-op percentile)
    participating = [tag for tag, val in hydraulic_intensities.items()
                     if np.isfinite(val) and val >= cfg.participation_intensity]

    if len(participating) >= cfg.min_signals:
        res.is_common_mode = True
        res.participating_signals = participating
        res.note = (f"{len(participating)} hydraulic signals show elevated "
                    f"movement together - possible common-mode disturbance "
                    f"(vessel motion, sloshing, or process-wide transient; "
                    f"not a single-sensor fault)")
    return res


def hydraulic_intensity_from_features(event_features) -> Optional[float]:
    """
    Derive a single 'movement intensity' for one operation's event features,
    used as the per-signal input to common-mode detection.

    Combines oscillation score and step rate - both capture short-timescale
    movement that vessel motion would induce in a hydraulic signal.
    """
    if event_features is None:
        return None
    osc = getattr(event_features, "oscillation_score", 0.0) or 0.0
    steps = getattr(event_features, "steps_per_min", 0.0) or 0.0
    # normalise step rate loosely; oscillation already 0..~1
    return float(osc + min(steps, 5.0) / 5.0)


def collect_hydraulic_intensities(
    operation_index: int,
    features_by_tag: dict,
) -> dict[str, float]:
    """
    Build {tag: intensity} for hydraulic signals in one operation.

    ``features_by_tag`` maps tag -> list[OperationEventFeatures] (across ops);
    we pick the entry for this operation_index.
    """
    out: dict[str, float] = {}
    for tag, feats in features_by_tag.items():
        if not is_hydraulic(tag):
            continue
        ef = next((f for f in feats if f.operation_index == operation_index), None)
        intensity = hydraulic_intensity_from_features(ef)
        if intensity is not None:
            out[tag] = intensity
    return out
