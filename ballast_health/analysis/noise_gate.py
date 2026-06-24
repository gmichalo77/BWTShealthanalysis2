"""
Noise gating: decide whether a signal is *inherently* erratic, so that the
point-level within-operation detectors (spike, step_change) are not run on
signals that are noisy by nature and would otherwise produce thousands of
meaningless flags.

This directly implements the supervisor's caution against over-eager flagging:
a signal that is always jumpy should not generate a flag for every jump.

How "noisy" is judged
---------------------
For a given segment we compute, from consecutive-sample differences:

  * noise_ratio  = mean(|delta|) / value_range
        How large the typical step is relative to the signal's own span. A
        smooth process value (pressure ramping, temperature drifting) has a
        small noise_ratio even if it wanders; a genuinely noisy signal (an
        erratic flow switch) has a large one.

A signal whose noise_ratio exceeds a threshold is classified noisy, and the
point-level detectors are suppressed for it (shape detectors that look at the
whole-operation pattern - flatline, oscillation - still run, and the
across-operation detectors always run, since those summarise rather than flag
every point).

The classification is made per (signal, operation) and then taken across
operations: a signal is treated as noisy if it is noisy in the majority of the
operations in which it appears. This avoids being fooled by a single quiet run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class NoiseGateConfig:
    # noise_ratio above this => the segment is "noisy"
    noise_ratio_threshold: float = 0.02
    # a signal is treated as noisy overall if it is noisy in at least this
    # fraction of the operations it appears in
    noisy_op_fraction: float = 0.5
    # need at least this many samples in a segment to judge noisiness
    min_samples: int = 20


@dataclass
class NoiseAssessment:
    tag: str
    noisy: bool
    mean_noise_ratio: float
    noisy_op_fraction: float
    n_ops_assessed: int
    per_op_noise_ratio: dict = field(default_factory=dict)  # op_index -> ratio


def segment_noise_ratio(v: np.ndarray) -> Optional[float]:
    """noise_ratio for one segment, or None if too short / degenerate."""
    if v is None or v.size < 2:
        return None
    rng = float(np.nanmax(v) - np.nanmin(v))
    if rng <= 0:
        return 0.0
    d = np.diff(v)
    return float(np.mean(np.abs(d)) / rng)


class NoiseGate:
    """
    Accumulates per-operation noise measurements for each signal and yields a
    final noisy/clean verdict.

    Usage:
        gate = NoiseGate(cfg)
        for each (tag, op_index, v): gate.observe(tag, op_index, v)
        assessment = gate.assess(tag)        # -> NoiseAssessment
        if gate.is_noisy(tag): suppress point detectors
    """

    def __init__(self, config: Optional[NoiseGateConfig] = None):
        self.cfg = config or NoiseGateConfig()
        self._ratios: dict[str, dict[int, float]] = {}

    def observe(self, tag: str, op_index: int, v: np.ndarray) -> None:
        if v is None or v.size < self.cfg.min_samples:
            return
        r = segment_noise_ratio(v)
        if r is None:
            return
        self._ratios.setdefault(tag, {})[op_index] = r

    def assess(self, tag: str) -> NoiseAssessment:
        per_op = self._ratios.get(tag, {})
        if not per_op:
            return NoiseAssessment(tag, False, 0.0, 0.0, 0, {})
        ratios = np.array(list(per_op.values()), dtype=float)
        noisy_frac = float(np.mean(ratios > self.cfg.noise_ratio_threshold))
        noisy = noisy_frac >= self.cfg.noisy_op_fraction
        return NoiseAssessment(
            tag=tag,
            noisy=noisy,
            mean_noise_ratio=float(np.mean(ratios)),
            noisy_op_fraction=noisy_frac,
            n_ops_assessed=len(per_op),
            per_op_noise_ratio=dict(per_op),
        )

    def is_noisy(self, tag: str) -> bool:
        return self.assess(tag).noisy

    def all_assessments(self) -> dict[str, NoiseAssessment]:
        return {tag: self.assess(tag) for tag in self._ratios}
