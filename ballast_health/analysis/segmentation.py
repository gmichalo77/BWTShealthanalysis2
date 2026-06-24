"""
Operation segmentation: find the time windows during which the BWTS was actually
operating (a ballast or deballast run), so that anomaly detection can run on real
operations rather than idle periods.

Why this exists
---------------
The supervisor was explicit that anomalies should be judged on "system data where
they are in operation", and that comparisons are both *within* an operation and
*across* operations (e.g. pressure 2.5 / 5 / 1.5 bar across successive runs). To
do either we must first carve the continuous log into discrete operations.

How operations are detected
---------------------------
The electrolytic cells draw power only while the system runs, so a transformer
signal (voltage or current) is a reliable activity indicator. Following ERMA's
own approach (`_detect_voltage_periods`), we scan one activity signal and mark
runs where it stays above a threshold, closing a run when the signal drops for a
sustained period or when there is a long data gap.

Improvements over the original:
  * Activity signal and threshold are not hard-coded. Different installations
    scale voltage differently (e.g. a 0/5000 setpoint vs a 0-30 V feedback), so
    the threshold is derived RELATIVE to each signal's own active level, and we
    can fall back across candidate signals (current often ramps more
    informatively than a setpoint that jumps straight to max).
  * Signal-loss / fault values are excluded from the activity decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Iterable, Optional, Sequence

import pandas as pd

from ..io.discovery import DatasetInventory
from ..io.readers import DateOrder, read_signal_dataframe
from .signal_reference import (
    SignalKind,
    classify_tag,
    looks_like_signal_loss,
    quality_is_ok,
)


@dataclass
class Operation:
    """A single detected ballast/deballast operation window."""
    index: int
    start: datetime
    end: datetime
    activity_signal: str
    n_samples: int = 0
    peak_activity: Optional[float] = None

    @property
    def duration(self) -> timedelta:
        return self.end - self.start

    @property
    def duration_minutes(self) -> float:
        return self.duration.total_seconds() / 60.0

    def contains(self, ts: datetime) -> bool:
        return self.start <= ts <= self.end


@dataclass
class SegmentationConfig:
    """Tunables for operation detection (kept configurable per supervisor)."""
    # Fraction of a signal's active level used as the on/off threshold.
    active_fraction: float = 0.2
    # Absolute floor so tiny noise never counts as active.
    min_absolute: float = 1.0
    # Sustained below-threshold time before a run is considered ended.
    below_break_minutes: float = 5.0
    # A data gap longer than this also closes a run.
    gap_break_minutes: float = 30.0
    # Discard runs shorter than this (spurious blips).
    min_duration_seconds: float = 95.0
    # Preference order of signal kinds to use as the activity indicator.
    activity_kinds: tuple = (SignalKind.CURRENT, SignalKind.VOLTAGE)


def _load_ok_series(path: str, tag: str, date_order: DateOrder) -> pd.DataFrame:
    """Load one signal, keep numeric OK rows, drop signal-loss underflow."""
    df = read_signal_dataframe(path, date_order=date_order, numeric_only=True)
    if df.empty:
        return df
    ok = df["quality_raw"].map(quality_is_ok)
    df = df[ok]
    if df.empty:
        return df
    # remove 4-20mA signal-loss values from the activity decision
    not_loss = ~df["value"].map(lambda v: looks_like_signal_loss(tag, v))
    df = df[not_loss]
    return df.dropna(subset=["timestamp", "value"]).sort_values("timestamp")


def _gather_activity_series(
    inv: DatasetInventory,
    date_order: DateOrder,
    cfg: SegmentationConfig,
    window_start=None,
    window_end=None,
) -> tuple[Optional[str], Optional[pd.DataFrame]]:
    """
    Choose and load an activity signal. Tries each preferred kind; within a kind,
    concatenates all matching tags (covers multiple transformers/sides) and uses
    the row-wise max as the activity envelope.

    When a window is given, files whose name shows they fall entirely outside it
    are skipped (performance lever on multi-year datasets).
    """
    from .engine import _file_in_window  # local import avoids circular dependency
    for kind in cfg.activity_kinds:
        tags = [t for t in inv.signals if classify_tag(t) == kind]
        if not tags:
            continue
        frames = []
        for tag in tags:
            src = inv.signals[tag]
            for f in src.files:
                if not _file_in_window(f, window_start, window_end):
                    continue
                d = _load_ok_series(f, tag, date_order)
                if not d.empty:
                    frames.append(d[["timestamp", "value"]])
        if not frames:
            continue
        allrows = pd.concat(frames, ignore_index=True)
        if allrows.empty:
            continue
        # envelope: max activity across all transformers at each timestamp
        env = (
            allrows.groupby("timestamp", as_index=False)["value"].max()
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        label = f"{kind.value} envelope ({len(tags)} tags)"
        return label, env
    return None, None


def detect_operations(
    inv: DatasetInventory,
    *,
    date_order: DateOrder = DateOrder.MDY,
    config: Optional[SegmentationConfig] = None,
    window_start=None,
    window_end=None,
) -> list[Operation]:
    """
    Detect operation windows for a dataset.

    Returns a chronological list of :class:`Operation`. Empty if no usable
    activity signal exists. When a window is given, only files overlapping it are
    read (performance lever on multi-year datasets).
    """
    cfg = config or SegmentationConfig()
    label, env = _gather_activity_series(inv, date_order, cfg,
                                         window_start, window_end)
    if env is None or env.empty:
        return []

    # Determine the active threshold relative to this signal's active level.
    active_level = env["value"][env["value"] >= cfg.min_absolute]
    if active_level.empty:
        return []
    # Use a high percentile as the representative "on" level, then take a
    # fraction of it as the threshold (robust to a setpoint that jumps to max
    # as well as a feedback that ramps).
    on_level = float(active_level.quantile(0.75))
    threshold = max(cfg.min_absolute, on_level * cfg.active_fraction)

    ops = _scan_runs(env, threshold, cfg, label)
    return ops


def _scan_runs(
    env: pd.DataFrame,
    threshold: float,
    cfg: SegmentationConfig,
    label: str,
) -> list[Operation]:
    below_break = timedelta(minutes=cfg.below_break_minutes)
    gap_break = timedelta(minutes=cfg.gap_break_minutes)
    min_dur = timedelta(seconds=cfg.min_duration_seconds)

    runs: list[tuple[datetime, datetime, int, float]] = []
    start_ts: Optional[datetime] = None
    last_active_ts: Optional[datetime] = None
    below_start_ts: Optional[datetime] = None
    prev_ts: Optional[datetime] = None
    n_samples = 0
    peak = 0.0

    for ts, val in zip(env["timestamp"], env["value"]):
        # close on long data gap
        if start_ts is not None and prev_ts is not None and (ts - prev_ts) > gap_break:
            end_ts = last_active_ts or prev_ts
            if start_ts <= end_ts:
                runs.append((start_ts, end_ts, n_samples, peak))
            start_ts = last_active_ts = below_start_ts = None
            n_samples = 0
            peak = 0.0

        if val >= threshold:
            if start_ts is None:
                start_ts = ts
                n_samples = 0
                peak = 0.0
            last_active_ts = ts
            below_start_ts = None
            n_samples += 1
            if val > peak:
                peak = val
        elif start_ts is not None:
            if below_start_ts is None:
                below_start_ts = ts
            if ts - below_start_ts >= below_break:
                end_ts = last_active_ts or below_start_ts
                if start_ts <= end_ts:
                    runs.append((start_ts, end_ts, n_samples, peak))
                start_ts = last_active_ts = below_start_ts = None
                n_samples = 0
                peak = 0.0

        prev_ts = ts

    if start_ts is not None and last_active_ts is not None and start_ts <= last_active_ts:
        runs.append((start_ts, last_active_ts, n_samples, peak))

    # merge overlaps/adjacency then filter by duration
    merged: list[list] = []
    for s, e, n, pk in sorted(runs, key=lambda r: (r[0], r[1])):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
            merged[-1][2] += n
            merged[-1][3] = max(merged[-1][3], pk)
        else:
            merged.append([s, e, n, pk])

    ops: list[Operation] = []
    idx = 1
    for s, e, n, pk in merged:
        if (e - s) >= min_dur:
            ops.append(Operation(
                index=idx, start=s, end=e, activity_signal=label,
                n_samples=n, peak_activity=pk,
            ))
            idx += 1
    return ops


def summarize_operations(ops: Sequence[Operation]) -> pd.DataFrame:
    """A compact table of detected operations for display / inspection."""
    return pd.DataFrame([
        {
            "operation": o.index,
            "start": o.start,
            "end": o.end,
            "duration_min": round(o.duration_minutes, 1),
            "activity_signal": o.activity_signal,
            "peak_activity": o.peak_activity,
            "samples": o.n_samples,
        }
        for o in ops
    ])
