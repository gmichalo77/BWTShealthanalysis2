"""
Signal profiling: scan every signal in a dataset and compute the descriptive
statistics needed to (a) sanity-check the data and (b) help answer the open
questions to the vendor/supervisor about units, quality codes, and coverage.

For each signal we compute, in a single streaming pass (so even 2M-row files are
fine):

  * row counts (total, numeric, text, empty, bad-timestamp)
  * value stats for numeric signals: min / max / mean / stdev / a few quantiles
  * distinct value count (capped) - distinguishes binary/state tags from analogue
  * quality-code distribution (the raw tokens and their counts)
  * time coverage: first and last timestamp, span
  * sampling cadence: median delta between consecutive samples (a robust proxy
    for the logging interval) and the largest gap

The profiler deliberately makes NO assumption about engineering units; it reports
the observed numeric range so a human can recognise, e.g., "0-42 with mean 26"
as plausibly degrees Celsius, or "0/1 only" as a boolean state.
"""

from __future__ import annotations

import math
import os
import statistics
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from ..io.discovery import DatasetInventory, SignalSource
from ..io.readers import DateOrder, ReadStats, iter_readings

# Cap on how many distinct numeric values we track before declaring the signal
# "analogue / high-cardinality". Keeps memory bounded and is enough to flag
# boolean (2), small-state (<=10), and counter-like signals.
_DISTINCT_CAP = 64
# Cap on samples retained for quantile estimation on huge files (reservoir-free:
# we just keep the first N, which is fine for range/quantile sanity-checking).
_QUANTILE_SAMPLE_CAP = 200_000


@dataclass
class SignalProfile:
    tag: str
    dataset: str
    files: int = 0
    bytes: int = 0

    rows_total: int = 0
    rows_numeric: int = 0
    rows_text: int = 0
    rows_empty: int = 0
    rows_bad_timestamp: int = 0

    v_min: Optional[float] = None
    v_max: Optional[float] = None
    v_mean: Optional[float] = None
    v_stdev: Optional[float] = None
    v_p05: Optional[float] = None
    v_p50: Optional[float] = None
    v_p95: Optional[float] = None

    distinct_numeric: Optional[int] = None    # None => exceeded cap (analogue)
    sample_distinct_values: list[float] = field(default_factory=list)

    text_value_samples: list[str] = field(default_factory=list)
    quality_counts: dict[str, int] = field(default_factory=dict)

    ts_first: Optional[datetime] = None
    ts_last: Optional[datetime] = None
    median_dt_seconds: Optional[float] = None
    max_gap_seconds: Optional[float] = None

    notes: list[str] = field(default_factory=list)

    @property
    def span_days(self) -> Optional[float]:
        if self.ts_first and self.ts_last:
            return (self.ts_last - self.ts_first).total_seconds() / 86400.0
        return None

    @property
    def looks_boolean(self) -> bool:
        return self.distinct_numeric is not None and self.distinct_numeric <= 2

    @property
    def looks_state(self) -> bool:
        return (
            self.distinct_numeric is not None
            and 2 < self.distinct_numeric <= 10
        )


def profile_signal(
    src: SignalSource,
    dataset_name: str,
    *,
    date_order: DateOrder = DateOrder.MDY,
) -> SignalProfile:
    """Stream all of a signal's files and produce a :class:`SignalProfile`."""
    prof = SignalProfile(
        tag=src.tag, dataset=dataset_name,
        files=src.file_count, bytes=src.total_bytes,
    )

    numeric_values: list[float] = []     # retained up to cap for quantiles
    distinct: set[float] = set()
    distinct_overflow = False
    last_ts: Optional[datetime] = None
    deltas: list[float] = []
    max_gap = 0.0

    # running mean/stdev via Welford to avoid holding everything
    n = 0
    mean = 0.0
    m2 = 0.0

    for f in sorted(src.files):
        for r in iter_readings(f, date_order=date_order):
            prof.rows_total += 1

            # quality distribution
            q = r.quality_raw
            prof.quality_counts[q] = prof.quality_counts.get(q, 0) + 1

            # timestamps & cadence
            if r.timestamp is None:
                prof.rows_bad_timestamp += 1
            else:
                if prof.ts_first is None or r.timestamp < prof.ts_first:
                    prof.ts_first = r.timestamp
                if prof.ts_last is None or r.timestamp > prof.ts_last:
                    prof.ts_last = r.timestamp
                if last_ts is not None:
                    dt = (r.timestamp - last_ts).total_seconds()
                    if dt >= 0:
                        deltas.append(dt)
                        if dt > max_gap:
                            max_gap = dt
                last_ts = r.timestamp

            # values
            if r.value is not None:
                prof.rows_numeric += 1
                v = r.value
                # Welford
                n += 1
                d = v - mean
                mean += d / n
                m2 += d * (v - mean)
                if prof.v_min is None or v < prof.v_min:
                    prof.v_min = v
                if prof.v_max is None or v > prof.v_max:
                    prof.v_max = v
                if not distinct_overflow:
                    distinct.add(v)
                    if len(distinct) > _DISTINCT_CAP:
                        distinct_overflow = True
                        distinct.clear()
                if len(numeric_values) < _QUANTILE_SAMPLE_CAP:
                    numeric_values.append(v)
            elif r.text_value is not None:
                prof.rows_text += 1
                if (
                    r.text_value not in prof.text_value_samples
                    and len(prof.text_value_samples) < 10
                ):
                    prof.text_value_samples.append(r.text_value)
            else:
                prof.rows_empty += 1

    # finalise stats
    if n > 0:
        prof.v_mean = mean
        prof.v_stdev = math.sqrt(m2 / n) if n > 1 else 0.0
    if numeric_values:
        numeric_values.sort()
        prof.v_p05 = _quantile(numeric_values, 0.05)
        prof.v_p50 = _quantile(numeric_values, 0.50)
        prof.v_p95 = _quantile(numeric_values, 0.95)
    if not distinct_overflow:
        prof.distinct_numeric = len(distinct)
        prof.sample_distinct_values = sorted(distinct)[:_DISTINCT_CAP]
    else:
        prof.distinct_numeric = None
    if deltas:
        prof.median_dt_seconds = statistics.median(deltas)
        prof.max_gap_seconds = max_gap

    _annotate(prof)
    return prof


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = q * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def _annotate(prof: SignalProfile) -> None:
    """Attach human-readable hints; never asserts units, only flags patterns."""
    if prof.rows_numeric == 0 and prof.rows_text > 0:
        prof.notes.append("text-valued signal (categorical/metadata)")
    if prof.looks_boolean:
        vals = prof.sample_distinct_values
        prof.notes.append(f"boolean/binary-like (values: {vals})")
    elif prof.looks_state:
        prof.notes.append(
            f"discrete state ({prof.distinct_numeric} levels: "
            f"{prof.sample_distinct_values})"
        )
    if (
        prof.v_min is not None
        and prof.v_max is not None
        and prof.v_min == prof.v_max
    ):
        prof.notes.append(f"constant value = {prof.v_min}")
    if prof.median_dt_seconds is not None and prof.max_gap_seconds is not None:
        if prof.median_dt_seconds > 0 and prof.max_gap_seconds > prof.median_dt_seconds * 50:
            gap_h = prof.max_gap_seconds / 3600.0
            prof.notes.append(f"has large gap(s) up to {gap_h:.1f} h")


@dataclass
class DatasetProfile:
    dataset: str
    signals: dict[str, SignalProfile] = field(default_factory=dict)

    def to_rows(self) -> list[dict]:
        """Flatten to dict rows suitable for a DataFrame / CSV / report table."""
        rows = []
        for p in self.signals.values():
            rows.append({
                "dataset": p.dataset,
                "tag": p.tag,
                "rows_total": p.rows_total,
                "rows_numeric": p.rows_numeric,
                "rows_text": p.rows_text,
                "rows_bad_ts": p.rows_bad_timestamp,
                "v_min": p.v_min,
                "v_p05": p.v_p05,
                "v_p50": p.v_p50,
                "v_mean": p.v_mean,
                "v_p95": p.v_p95,
                "v_max": p.v_max,
                "v_stdev": p.v_stdev,
                "distinct": p.distinct_numeric,
                "text_samples": "; ".join(p.text_value_samples) if p.text_value_samples else "",
                "quality_codes": ", ".join(
                    f"{k}:{v}" for k, v in sorted(p.quality_counts.items())
                ),
                "ts_first": p.ts_first.isoformat() if p.ts_first else "",
                "ts_last": p.ts_last.isoformat() if p.ts_last else "",
                "span_days": round(p.span_days, 2) if p.span_days is not None else None,
                "median_dt_s": p.median_dt_seconds,
                "max_gap_s": p.max_gap_seconds,
                "notes": "; ".join(p.notes),
            })
        return rows


def profile_dataset(
    inv: DatasetInventory,
    *,
    date_order: DateOrder = DateOrder.MDY,
    tags: Optional[list[str]] = None,
    progress: bool = False,
) -> DatasetProfile:
    """
    Profile every (or a subset of) signal in a dataset.

    ``tags`` lets callers profile a subset (useful for quick runs); default is all.
    """
    dp = DatasetProfile(dataset=inv.name)
    chosen = tags or list(inv.signals.keys())
    for i, tag in enumerate(chosen, 1):
        src = inv.signals.get(tag)
        if src is None:
            continue
        if progress:
            print(f"   [{i}/{len(chosen)}] profiling {tag} "
                  f"({src.total_bytes/1e6:.1f} MB)...", flush=True)
        dp.signals[tag] = profile_signal(src, inv.name, date_order=date_order)
    return dp
