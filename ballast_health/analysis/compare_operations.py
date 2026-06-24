"""
Comparative operation-level anomaly detection.

This is the detector the supervisor's logic points to: an operation is anomalous
not because an event occurred in it, but because its event-feature profile is
unusual compared with that SAME sensor's OTHER operations.

Core method
-----------
For each sensor and each feature (steps_per_min, max_step, total_mag_per_min,
large_steps_per_min, clustering, oscillation_score, osc_duration_frac):

  * Build a LEAVE-ONE-OUT baseline: when scoring operation N, the baseline is
    every OTHER operation's value for that feature (N excluded), so an extreme
    operation cannot inflate its own baseline and mask itself.
  * Compute a ROBUST z-score:

        z = (x - median) / (1.4826 * MAD)

    with a safety fallback chain when MAD is ~0 (all-similar operations), which
    would otherwise make z explode unfairly:

        MAD ~ 0  ->  use IQR/1.349 as the scale
        IQR ~ 0  ->  use mean absolute deviation from the median
        all ~ 0  ->  no spread at all => z = 0 (treat as not anomalous)

  * An operation is flagged if any feature's robust z exceeds the configured
    threshold (default 3.0), subject to the confidence tier below.

Confidence tiers (number of operations available as baseline)
-------------------------------------------------------------
    < 3 ops : do not flag; mark informational only (no baseline)
    3-5 ops : weak baseline -> only low-severity warnings, higher z threshold
    6-9 ops : comparative detection enabled (standard threshold)
    >=10 ops: full sensor-specific baseline (standard threshold, full confidence)

CPA_1 (8 operations) lands in the 6-9 tier: enough to check behaviour, NOT
enough to claim validation. Real validation belongs on the larger AKTEA_II set.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Sequence

import numpy as np

from .event_features import OperationEventFeatures


class Confidence(str, Enum):
    NONE = "none"          # <3 ops
    WEAK = "weak"          # 3-5
    STANDARD = "standard"  # 6-9
    FULL = "full"          # >=10


def confidence_for(n_ops: int) -> Confidence:
    if n_ops < 3:
        return Confidence.NONE
    if n_ops < 6:
        return Confidence.WEAK
    if n_ops < 10:
        return Confidence.STANDARD
    return Confidence.FULL


@dataclass
class ComparativeConfig:
    z_threshold: float = 3.0
    # weak tier uses a stricter threshold (fewer ops => less trust)
    z_threshold_weak: float = 4.0
    # features to compare (must exist in OperationEventFeatures.as_vector())
    features: tuple = (
        "steps_per_min", "max_step", "total_mag_per_min",
        "large_steps_per_min", "clustering", "oscillation_score",
    )
    # only consider an operation's feature if its baseline has at least this many
    # other operations with a finite value
    min_baseline: int = 2
    # adaptive-kNN bandwidth for the similarity-weighted baseline
    k_floor: int = 4
    k_fraction: float = 0.5


@dataclass
class ComparativeFinding:
    tag: str
    operation_index: int
    confidence: Confidence
    severity: float                 # 0..1 from the strongest feature z
    triggered_features: dict = field(default_factory=dict)  # feature -> (value, z)
    description: str = ""


# ---------------------------------------------------------------------------
# robust scale with fallback chain
# ---------------------------------------------------------------------------

def robust_scale_with_fallback(x: np.ndarray) -> float:
    """
    Robust spread estimate with graceful fallback when MAD collapses.

    MAD*1.4826 -> IQR/1.349 -> mean abs deviation -> 0.
    Returns 0.0 only when the data has genuinely no spread.
    """
    if x.size == 0:
        return 0.0
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    scale = mad * 1.4826
    if scale > 1e-12:
        return float(scale)
    # fallback 1: IQR
    q75, q25 = np.percentile(x, [75, 25])
    iqr = q75 - q25
    scale = iqr / 1.349
    if scale > 1e-12:
        return float(scale)
    # fallback 2: mean absolute deviation from median
    mean_abs = np.mean(np.abs(x - med))
    if mean_abs > 1e-12:
        return float(mean_abs)
    return 0.0


def robust_z_leave_one_out(values: np.ndarray, i: int) -> float:
    """
    Robust z-score of values[i] against the baseline of all OTHER values.

    Returns 0.0 if the baseline has no spread (all others identical) - we do not
    manufacture an anomaly from a zero denominator.
    """
    n = values.size
    if n < 2:
        return 0.0
    baseline = np.delete(values, i)
    finite = baseline[np.isfinite(baseline)]
    if finite.size < 1:
        return 0.0
    med = np.median(finite)
    scale = robust_scale_with_fallback(finite)
    if scale <= 0:
        # baseline perfectly flat; flag only if x differs from it at all, but
        # without a scale we cannot size the deviation -> treat as not anomalous
        return 0.0
    return float((values[i] - med) / scale)


# ---------------------------------------------------------------------------
# Similarity-weighted baseline (compare against operations of similar duration)
# ---------------------------------------------------------------------------
#
# An operation should be judged against operations LIKE IT, not against the whole
# pool, because operations span a huge duration range (minutes to hours) and a
# 9-minute top-up is not comparable to a 4-hour ballast. We weight each baseline
# operation by how close it is in LOG-duration to the operation being scored
# (log, because the meaningful gap between 9 min and 90 min equals that between
# 90 min and 9 h - each is one order of magnitude).
#
# Bandwidth is ADAPTIVE via k-nearest-neighbours: each operation's baseline is
# its k closest-duration operations (k scales with dataset size, with a floor),
# so every operation gets a usable baseline whether the ship has 3 operations or
# 24. This was chosen because operation counts vary too much across ships for any
# fixed bandwidth to work.

def adaptive_k(n_ops: int, k_floor: int = 4, fraction: float = 0.5) -> int:
    """Number of nearest-duration neighbours to use as baseline.

    Scales with dataset size (a fraction of all operations) but never below a
    floor, and never more than n_ops-1 (leave-one-out).
    """
    if n_ops <= 1:
        return 0
    k = max(k_floor, int(round(fraction * n_ops)))
    return min(k, n_ops - 1)


def _log_durations(durations: np.ndarray) -> np.ndarray:
    """log of durations (minutes), guarded against non-positive values."""
    d = np.asarray(durations, dtype=float)
    d = np.where(np.isfinite(d) & (d > 0), d, np.nan)
    return np.log(d)


def similarity_weights(
    log_durs: np.ndarray, i: int, k: int
) -> np.ndarray:
    """
    Weights for every operation as a baseline for operation i, based on
    log-duration proximity, restricted to the k nearest (kNN bandwidth).

    Operation i itself gets weight 0 (leave-one-out). The k nearest operations
    by |log-duration distance| get Gaussian-tapered weights (closest = highest);
    all others get 0. The Gaussian bandwidth is set to the distance of the k-th
    neighbour, so the taper adapts to how spread out the durations are.
    """
    n = log_durs.size
    w = np.zeros(n, dtype=float)
    li = log_durs[i]
    if not np.isfinite(li):
        # unknown duration -> fall back to uniform leave-one-out
        w[:] = 1.0
        w[i] = 0.0
        finite = np.isfinite(log_durs)
        w[~finite] = 0.0
        return w

    dist = np.abs(log_durs - li)
    dist[i] = np.inf  # exclude self
    dist[~np.isfinite(log_durs)] = np.inf  # exclude unknown-duration ops

    finite_mask = np.isfinite(dist)
    n_avail = int(np.sum(finite_mask))
    if n_avail == 0:
        return w
    k_eff = min(k, n_avail)

    # indices of the k nearest
    order = np.argsort(dist)
    nearest = order[:k_eff]
    kth_dist = dist[nearest[-1]]
    # bandwidth: kth distance (or a small floor if all equal)
    h = kth_dist if kth_dist > 1e-9 else 1.0
    for j in nearest:
        w[j] = math.exp(-0.5 * (dist[j] / h) ** 2)
    return w


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted median of values (ignores non-finite values/zero weights)."""
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    v = values[mask]
    w = weights[mask]
    if v.size == 0:
        return float("nan")
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cw = np.cumsum(w)
    cutoff = cw[-1] / 2.0
    idx = np.searchsorted(cw, cutoff)
    idx = min(idx, v.size - 1)
    return float(v[idx])


def weighted_robust_scale(values: np.ndarray, weights: np.ndarray, center: float) -> float:
    """
    Weighted robust spread: weighted median absolute deviation from `center`,
    scaled to std-equivalent, with the same MAD->IQR->mean-abs fallback chain.
    """
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    v = values[mask]
    w = weights[mask]
    if v.size == 0:
        return 0.0
    abs_dev = np.abs(v - center)
    wmad = weighted_median(abs_dev, w)
    scale = wmad * 1.4826
    if scale > 1e-12:
        return float(scale)
    # fallback: weighted mean absolute deviation
    total = np.sum(w)
    if total > 0:
        mean_abs = float(np.sum(w * abs_dev) / total)
        if mean_abs > 1e-12:
            return mean_abs
    return 0.0


def similarity_weighted_z(
    values: np.ndarray, durations: np.ndarray, i: int, k: int
) -> tuple:
    """
    Robust z-score of values[i] against a duration-similarity-weighted baseline.

    Returns (z, n_effective_baseline) where n_effective_baseline is the number of
    operations with nonzero weight (so callers can require a minimum).
    """
    log_durs = _log_durations(durations)
    w = similarity_weights(log_durs, i, k)
    n_eff = int(np.sum((w > 0) & np.isfinite(values)))
    if n_eff < 1 or not np.isfinite(values[i]):
        return 0.0, n_eff
    center = weighted_median(values, w)
    if not np.isfinite(center):
        return 0.0, n_eff
    scale = weighted_robust_scale(values, w, center)
    if scale <= 0:
        return 0.0, n_eff
    return float((values[i] - center) / scale), n_eff


# ---------------------------------------------------------------------------
# the detector
# ---------------------------------------------------------------------------

def detect_comparative_anomalies(
    tag: str,
    features_per_op: Sequence[OperationEventFeatures],
    cfg: Optional[ComparativeConfig] = None,
    *,
    baseline_mode: str = "similarity",
    durations: Optional[Sequence[float]] = None,
) -> list[ComparativeFinding]:
    """
    Compare each operation's event features against the sensor's other operations.

    ``baseline_mode``:
      * "similarity" (default): baseline = operations of SIMILAR DURATION, via an
        adaptive-kNN log-duration weighting. This is the right default because
        operations span a huge duration range and only like-duration operations
        are fairly comparable. Requires ``durations`` (one per operation, in
        minutes, aligned with ``features_per_op``); falls back to leave_one_out
        if durations are missing.
      * "leave_one_out": baseline = all OTHER operations, equally weighted
        (offline, duration-agnostic).
      * "prior_only": baseline = operations strictly BEFORE this one (simulates
        live monitoring). Operations with too few priors produce no finding.

    Returns one ComparativeFinding per operation that exceeds the z threshold
    (subject to confidence tier).
    """
    cfg = cfg or ComparativeConfig()
    n_ops = len(features_per_op)
    conf = confidence_for(n_ops)
    if conf is Confidence.NONE:
        return []  # not enough operations to compare

    z_thresh = cfg.z_threshold_weak if conf is Confidence.WEAK else cfg.z_threshold

    # assemble feature matrix: rows=operations, cols=features
    feat_names = list(cfg.features)
    op_indices = [f.operation_index for f in features_per_op]
    matrix = np.full((n_ops, len(feat_names)), np.nan, dtype=float)
    for r, f in enumerate(features_per_op):
        vec = f.as_vector()
        for c, name in enumerate(feat_names):
            matrix[r, c] = vec.get(name, np.nan)

    # duration vector for similarity weighting
    dur_arr = None
    if baseline_mode == "similarity":
        if durations is not None and len(durations) == n_ops:
            dur_arr = np.asarray(durations, dtype=float)
        else:
            baseline_mode = "leave_one_out"  # safe fallback
    k = adaptive_k(n_ops, cfg.k_floor, cfg.k_fraction)

    findings: list[ComparativeFinding] = []
    for r in range(n_ops):
        triggered: dict[str, tuple] = {}
        for c, name in enumerate(feat_names):
            col = matrix[:, c]
            if not np.isfinite(col[r]):
                continue
            if baseline_mode == "similarity":
                z, n_base = similarity_weighted_z(col, dur_arr, r, k)
            elif baseline_mode == "prior_only":
                baseline = col[:r]
                z = _robust_z_against(col[r], baseline)
                n_base = int(np.sum(np.isfinite(baseline)))
            else:
                baseline = np.delete(col, r)
                z = robust_z_leave_one_out(col, r)
                n_base = int(np.sum(np.isfinite(baseline)))
            if n_base < cfg.min_baseline:
                continue
            if abs(z) >= z_thresh:
                triggered[name] = (float(col[r]), float(z))

        if triggered:
            max_z = max(abs(z) for _, z in triggered.values())
            severity = min(1.0, 0.5 * max_z / z_thresh)
            if conf is Confidence.WEAK:
                severity = min(severity, 0.5)
            findings.append(ComparativeFinding(
                tag=tag, operation_index=op_indices[r], confidence=conf,
                severity=severity, triggered_features=triggered,
                description=_describe(tag, op_indices[r], triggered, conf),
            ))
    return findings


def _robust_z_against(x: float, baseline: np.ndarray) -> float:
    """Robust z of x against an explicit baseline array (for prior-only mode)."""
    finite = baseline[np.isfinite(baseline)]
    if finite.size < 1:
        return 0.0
    med = np.median(finite)
    scale = robust_scale_with_fallback(finite)
    if scale <= 0:
        return 0.0
    return float((x - med) / scale)


def _describe(tag: str, op_idx: int, triggered: dict, conf: Confidence) -> str:
    parts = []
    for name, (val, z) in sorted(triggered.items(), key=lambda kv: -abs(kv[1][1])):
        parts.append(f"{name}={val:.3g} (z={z:+.1f})")
    tier = "" if conf is Confidence.FULL else f" [{conf.value}-confidence]"
    return (f"{tag} operation {op_idx} unusual vs its own baseline{tier}: "
            + ", ".join(parts))
