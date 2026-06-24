"""
Anomaly engine: orchestrates the full health analysis for one ship's dataset.

Pipeline
--------
1. Segment the data into operations (segmentation.py).
2. For each signal, for each operation: slice the OK samples, run the
   within-operation detectors, and compute a per-operation summary.
3. For each signal: run the across-operation detectors on its summary series.
4. Pair valve command/feedback signals and run the mismatch detector.
5. Collect everything into a single AnalysisResult.

This module is the single entry point the UI calls. Everything below it is
modular and independently usable (per the supervisor's PyModule requirement).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np
import pandas as pd

from ..io.discovery import DatasetInventory
from ..io.readers import DateOrder, read_signal_dataframe
from .across_operation import (
    AcrossOpConfig,
    AcrossOpFinding,
    OpSummary,
    analyze_summaries,
    detect_valve_mismatch,
    summarize_sensor_in_op,
)
from .segmentation import Operation, SegmentationConfig, detect_operations
from .signal_reference import (
    SignalKind,
    classify_tag,
    is_out_of_operating_range,
    looks_like_signal_loss,
    quality_is_ok,
)
from .signal_names import map_signal_name
from .within_operation import WithinOpConfig, WithinOpFinding, analyze_segment
from .noise_gate import NoiseGate, NoiseGateConfig, NoiseAssessment
from .aggregation import AggregatedFinding, aggregate_within_findings, POINT_LEVEL_DETECTORS
from .event_features import (
    EventFeatureConfig, OperationEventFeatures, extract_event_features,
)
from .compare_operations import (
    ComparativeConfig, ComparativeFinding, Confidence, confidence_for,
    detect_comparative_anomalies,
)
from .alarm_parser import parse_alarm_tree
from .alarm_correlation import (
    CorrelationConfig, OperationAlarmContext, apply_alarm_adjustments,
    correlate_alarms_to_operations, flagged_signals_from_findings,
    subsystems_for_tag,
)
from .channel_health import (
    ChannelHealth, ChannelHealthConfig, ChannelClass, assess_channel,
    select_live_channels, summarize_channel_health,
)
from .common_mode import (
    CommonModeConfig, CommonModeResult, detect_common_mode,
    collect_hydraulic_intensities,
)
from .interpretation import (
    FindingStatus, InterpretationConfig, InterpretedFinding, OperationContext,
    interpret_finding,
)
from .sensor_expectations import expectation_for_tag, is_hydraulic
from .date_format import detect_date_format, DateFormatResult, DateDecision


@dataclass
class SignalLoadIssues:
    """Counts of bad-data conditions found while loading a signal."""
    fault_quality_rows: int = 0
    signal_loss_rows: int = 0
    out_of_range_rows: int = 0
    nan_rows: int = 0
    total_rows: int = 0


@dataclass
class CommonModeMiniFlag:
    """An explicit, human-facing note that several hydraulic sensors moved
    together in an operation - surfaced (not silent) so the human can judge,
    without asserting a cause."""
    operation_index: int
    n_signals: int
    signals: list = field(default_factory=list)
    note: str = ""


@dataclass
class SignalLossFinding:
    """A first-class signal-loss (4-20mA broken-wire) finding for a live channel
    that intermittently drops to the loss floor."""
    tag: str
    signal: str
    loss_fraction: float
    n_loss_rows: int
    corroborated_by_alarm: bool = False
    description: str = ""


@dataclass
class AnalysisResult:
    dataset: str
    operations: list[Operation] = field(default_factory=list)
    within_findings: list[WithinOpFinding] = field(default_factory=list)
    across_findings: list[AcrossOpFinding] = field(default_factory=list)
    comparative_findings: list[ComparativeFinding] = field(default_factory=list)
    aggregated_within: list[AggregatedFinding] = field(default_factory=list)
    signal_loss_findings: list = field(default_factory=list)  # SignalLossFinding
    event_features: dict = field(default_factory=dict)   # tag -> list[OperationEventFeatures]
    noise_assessments: dict = field(default_factory=dict)  # tag -> NoiseAssessment
    summaries: dict = field(default_factory=dict)   # tag -> list[OpSummary]
    load_issues: dict = field(default_factory=dict)  # tag -> SignalLoadIssues
    channel_health: dict = field(default_factory=dict)  # tag -> ChannelHealth
    channel_health_summary: dict = field(default_factory=dict)
    live_channels: list = field(default_factory=list)
    excluded_channels: dict = field(default_factory=dict)  # tag -> reason
    common_mode: dict = field(default_factory=dict)  # op_index -> CommonModeResult
    common_mode_flags: list = field(default_factory=list)  # CommonModeMiniFlag (human-facing)
    alarms: object = None                            # alarms DataFrame
    alarm_contexts: dict = field(default_factory=dict)  # op_index -> OperationAlarmContext
    adjusted_findings: object = None                 # findings DataFrame after alarm adjustment
    interpreted_findings: object = None              # findings DataFrame after interpretation
    insufficient_data: bool = False
    insufficient_reason: str = ""
    date_format: object = None       # DateFormatResult (how the date order was decided)
    skipped: list = field(default_factory=list)

    @property
    def n_findings(self) -> int:
        return (len(self.aggregated_within) + len(self.across_findings)
                + len(self.comparative_findings) + len(self.signal_loss_findings))

    @property
    def n_raw_within(self) -> int:
        return len(self.within_findings)


@dataclass
class EngineConfig:
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    within: WithinOpConfig = field(default_factory=WithinOpConfig)
    across: AcrossOpConfig = field(default_factory=AcrossOpConfig)
    noise_gate: NoiseGateConfig = field(default_factory=NoiseGateConfig)
    events: EventFeatureConfig = field(default_factory=EventFeatureConfig)
    comparative: ComparativeConfig = field(default_factory=ComparativeConfig)
    correlation: CorrelationConfig = field(default_factory=CorrelationConfig)
    channel_health: ChannelHealthConfig = field(default_factory=ChannelHealthConfig)
    common_mode: CommonModeConfig = field(default_factory=CommonModeConfig)
    interpretation: InterpretationConfig = field(default_factory=InterpretationConfig)
    date_order: DateOrder = DateOrder.MDY
    # if set, use this date order explicitly (user override after an ambiguous
    # auto-detection). If None, the engine auto-detects per ship from the data.
    date_order_override: Optional[DateOrder] = None
    # whether to auto-detect the date format from the data (recommended)
    auto_detect_date_format: bool = True
    # baseline mode for comparative detection:
    #   "similarity" (default) - compare op N against operations of similar
    #       duration via adaptive-kNN log-duration weighting (handles the wide
    #       operation-duration range so short/long ops aren't naively compared)
    #   "leave_one_out" - compare op N against all others, equally weighted
    #   "prior_only" - compare op N against earlier ops only (simulates live)
    baseline_mode: str = "similarity"
    # only analyse these kinds (None => all numeric sensor kinds)
    include_kinds: Optional[tuple] = None
    # kinds to never run shape analysis on (counters, etc.)
    exclude_kinds: tuple = (SignalKind.HOURS,)
    # whether to suppress point-level detectors on noise-gated signals
    apply_noise_gate: bool = True
    # whether to parse alarms and apply alarm-aware adjustments
    use_alarms: bool = True
    # whether to exclude structurally-dead channels before analysis
    exclude_dead_channels: bool = True
    # minimum operations below which the whole dataset is flagged insufficient
    min_operations_for_analysis: int = 3
    # fraction of rows at signal-loss floor to raise an intermittent-loss finding
    # (on an otherwise-live channel) - between this and the dead threshold
    signal_loss_finding_min_fraction: float = 0.02


def _load_clean_signal(
    path: str, tag: str, date_order: DateOrder
) -> tuple[pd.DataFrame, SignalLoadIssues, np.ndarray]:
    """
    Load a signal and split valid readings from fault conditions.

    Returns (clean_df, issues, all_quality_ok_values):
      * clean_df: OK, in-range, non-signal-loss numeric rows (for detectors)
      * all_quality_ok_values: every quality-OK finite value INCLUDING the
        signal-loss/out-of-range ones (channel-health needs to see the loss
        floor to classify dead channels)
    NaN values are counted and dropped, never crashing the pipeline.
    """
    issues = SignalLoadIssues()
    df = read_signal_dataframe(path, date_order=date_order, numeric_only=True)
    issues.total_rows = len(df)
    if df.empty or "value" not in df.columns or "timestamp" not in df.columns:
        return (df if not df.empty else pd.DataFrame(columns=["timestamp", "value"])), issues, np.array([])

    nan_mask = df["value"].isna()
    issues.nan_rows = int(nan_mask.sum())
    df = df[~nan_mask]
    if df.empty:
        return df, issues, np.array([])

    ok = df["quality_raw"].map(quality_is_ok)
    issues.fault_quality_rows = int((~ok).sum())
    df = df[ok]
    if df.empty:
        return df, issues, np.array([])

    all_ok_values = df["value"].to_numpy(dtype=float)

    loss = df["value"].map(lambda v: looks_like_signal_loss(tag, v))
    issues.signal_loss_rows = int(loss.sum())
    df = df[~loss]

    oor = df["value"].map(lambda v: is_out_of_operating_range(tag, v))
    issues.out_of_range_rows = int(oor.sum())
    df = df[~oor]

    if "timestamp" not in df.columns or "value" not in df.columns:
        return pd.DataFrame(columns=["timestamp", "value"]), issues, all_ok_values
    clean = df.dropna(subset=["timestamp", "value"]).sort_values("timestamp")
    return clean, issues, all_ok_values


_FILE_DATE_PATTERNS = [
    # D<YYMMDD>N.csv  (e.g. D2406290.csv -> 2024-06-29) - CPA / AKTEA style
    (re.compile(r"D(\d{2})(\d{2})(\d{2})\d?\.csv$", re.I), "ymd2"),
    # <name>_YYYY-MM.csv (e.g. ..._2026-06.csv) - DataVolt/Spyros style
    (re.compile(r"_(\d{4})-(\d{2})\.csv$", re.I), "ym4"),
    # <name>_YYYY-MM-DD.csv
    (re.compile(r"_(\d{4})-(\d{2})-(\d{2})\.csv$", re.I), "ymd4"),
]


def _file_date_range(path: str):
    """Best-effort (start, end) date covered by a signal file, from its name.

    Returns (start_date, end_date) as naive dates, or None if the name carries
    no recognizable date (in which case the file must not be skipped).
    """
    import datetime as _dt
    name = os.path.basename(path)
    for rx, kind in _FILE_DATE_PATTERNS:
        m = rx.search(name)
        if not m:
            continue
        try:
            if kind == "ymd2":
                yy, mm, dd = int(m.group(1)), int(m.group(2)), int(m.group(3))
                year = 2000 + yy
                d = _dt.date(year, mm, dd)
                return d, d
            if kind == "ymd4":
                d = _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                return d, d
            if kind == "ym4":
                year, mm = int(m.group(1)), int(m.group(2))
                start = _dt.date(year, mm, 1)
                # end of month
                if mm == 12:
                    end = _dt.date(year, 12, 31)
                else:
                    end = _dt.date(year, mm + 1, 1) - _dt.timedelta(days=1)
                return start, end
        except (ValueError, TypeError):
            return None
    return None


def _file_in_window(path: str, window_start, window_end) -> bool:
    """Whether a signal file could contain rows within the window.

    Conservative: if the file's date can't be parsed from its name, returns True
    (never skip a file we're unsure about). A small padding day absorbs the
    day-level date jitter that Modbus can introduce.
    """
    if window_start is None and window_end is None:
        return True
    rng = _file_date_range(path)
    if rng is None:
        return True  # unknown -> keep, to be safe
    import datetime as _dt
    fstart, fend = rng
    pad = _dt.timedelta(days=2)  # absorb day-level jitter / tz edges
    if window_start is not None:
        ws = window_start.date() if hasattr(window_start, "date") else window_start
        if fend < ws - pad:
            return False
    if window_end is not None:
        we = window_end.date() if hasattr(window_end, "date") else window_end
        if fstart > we + pad:
            return False
    return True


def _concat_signal(inv: DatasetInventory, tag: str, date_order: DateOrder,
                   window_start=None, window_end=None):
    """Load and concatenate one signal's files, skipping files whose name shows
    they fall entirely outside the requested window (a real performance lever on
    multi-year datasets where each signal has one file per export period).

    Returns (clean_df, issues, pooled_ok_values).
    """
    src = inv.signals[tag]
    frames = []
    all_vals = []
    agg = SignalLoadIssues()
    for f in src.files:
        if not _file_in_window(f, window_start, window_end):
            continue
        df, iss, ok_vals = _load_clean_signal(f, tag, date_order)
        agg.fault_quality_rows += iss.fault_quality_rows
        agg.signal_loss_rows += iss.signal_loss_rows
        agg.out_of_range_rows += iss.out_of_range_rows
        agg.nan_rows += iss.nan_rows
        agg.total_rows += iss.total_rows
        if not df.empty:
            frames.append(df)
        if ok_vals.size:
            all_vals.append(ok_vals)
    if frames:
        full = pd.concat(frames, ignore_index=True).sort_values("timestamp")
    else:
        full = pd.DataFrame(columns=["timestamp", "value"])
    pooled = np.concatenate(all_vals) if all_vals else np.array([])
    return full, agg, pooled


def analyze_dataset(
    inv: DatasetInventory,
    *,
    config: Optional[EngineConfig] = None,
    progress=None,
    window_start=None,
    window_end=None,
) -> AnalysisResult:
    """Run the full health analysis for one ship's dataset.

    ``window_start`` / ``window_end`` (tz-aware datetimes or None) restrict the
    analysis to operations within that period - this is both the period-analysis
    behaviour the tool is for and the performance lever (only the selected window
    is processed).
    """
    cfg = config or EngineConfig()
    result = AnalysisResult(dataset=inv.name)

    # ---- determine the date order (per ship) ----
    # priority: explicit override > auto-detect from data > config default
    effective_order = cfg.date_order
    if cfg.date_order_override is not None:
        effective_order = cfg.date_order_override
        result.date_format = DateFormatResult(
            order=cfg.date_order_override, decision=DateDecision.ASSUMED,
            note="Date format set manually by the user.",
        )
    elif cfg.auto_detect_date_format:
        det = detect_date_format(inv)
        result.date_format = det
        if det.order is not None:
            effective_order = det.order
        # if AMBIGUOUS (det.order is None and not ISO), we keep the config
        # default but the result flags that the user should choose; the UI
        # surfaces det.needs_user_choice.
    # make the effective order available to the rest of the pipeline
    cfg = replace(cfg, date_order=effective_order)

    # 1. operations
    ops = detect_operations(inv, date_order=cfg.date_order, config=cfg.segmentation,
                            window_start=window_start, window_end=window_end)

    # restrict to the selected time window if given
    if window_start is not None or window_end is not None:
        ops = [o for o in ops
               if (window_start is None or o.end >= window_start)
               and (window_end is None or o.start <= window_end)]
        # re-index operations 1..N within the window for clean display
        for new_idx, o in enumerate(ops, 1):
            o.index = new_idx

    result.operations = ops
    if not ops:
        result.skipped.append("no operations detected in the selected period")
        result.insufficient_data = True
        result.insufficient_reason = (
            "No ballast/deballast operations were detected in the selected period.")
        return result

    # insufficient-data guard: too few operations to judge anything reliably.
    # We still report what we can (channel health, signal loss) but mark the
    # comparative/statistical findings as low-confidence.
    if len(ops) < cfg.min_operations_for_analysis:
        result.insufficient_data = True
        result.insufficient_reason = (
            f"Only {len(ops)} operation(s) in the selected period - too few for "
            f"reliable comparative anomaly detection. Channel-health and "
            f"signal-loss checks are still valid; statistical findings are "
            f"low-confidence.")

    # choose signals to analyse
    tags = []
    for tag in inv.signals:
        kind = classify_tag(tag)
        if kind in cfg.exclude_kinds:
            continue
        if cfg.include_kinds and kind not in cfg.include_kinds:
            continue
        tags.append(tag)

    valve_cmd: dict = {}     # base valve id -> OpSummary list (command)
    valve_fb: dict = {}      # base valve id -> OpSummary list (feedback)

    # First pass: load each signal, assess channel health, and (for live
    # channels) slice into per-operation segments + feed the noise gate.
    gate = NoiseGate(cfg.noise_gate)
    segments_by_tag: dict[str, list] = {}

    for ti, tag in enumerate(tags, 1):
        if progress:
            progress(ti, len(tags), tag)
        full, issues, pooled_ok = _concat_signal(
            inv, tag, cfg.date_order,
            window_start=window_start, window_end=window_end,
        )
        result.load_issues[tag] = issues

        # ---- channel health (uses pooled OK values incl. loss-floor) ----
        health = assess_channel(
            tag, pooled_ok, n_text=0, n_nan=issues.nan_rows,
            cfg=cfg.channel_health,
        )
        result.channel_health[tag] = health

        # signal-loss as a first-class finding: a LIVE channel that nonetheless
        # spends a meaningful fraction at the loss floor has intermittent
        # broken-wire events worth surfacing (never downgraded later).
        if (health.cls is ChannelClass.LIVE
                and health.signal_loss_fraction >= cfg.signal_loss_finding_min_fraction):
            result.signal_loss_findings.append(SignalLossFinding(
                tag=tag, signal=map_signal_name(tag) or tag,
                loss_fraction=health.signal_loss_fraction,
                n_loss_rows=issues.signal_loss_rows,
                description=(f"{map_signal_name(tag) or tag} drops to the 4-20 mA "
                            f"signal-loss floor in "
                            f"{health.signal_loss_fraction*100:.1f}% of readings "
                            f"(intermittent broken-wire / connection fault)"),
            ))

        # exclude structurally-dead channels from further analysis
        if cfg.exclude_dead_channels and not health.is_analysable:
            result.excluded_channels[tag] = health.cls.value
            continue

        if full.empty:
            continue

        seg_list = []
        for op in ops:
            mask = (full["timestamp"] >= op.start) & (full["timestamp"] <= op.end)
            seg = full[mask]
            if seg.empty:
                continue
            ts = seg["timestamp"].values.astype("datetime64[s]")
            v = seg["value"].values.astype(float)
            seg_list.append((op, ts, v))
            gate.observe(tag, op.index, v)
        if seg_list:
            segments_by_tag[tag] = seg_list

    # channel-health summary + live-channel selection (resolves dead/live
    # sibling duplicates, e.g. Spyros PIT_1 dead vs PIT_1_A live)
    result.channel_health_summary = summarize_channel_health(result.channel_health)
    chosen = select_live_channels(result.channel_health)
    result.live_channels = sorted(set(chosen.values()))

    # finalise noise verdicts
    result.noise_assessments = gate.all_assessments()

    # Second pass: run detectors on the cached segments.
    #  - whole-op shape detectors (flatline, oscillation) via analyze_segment
    #  - per-operation EVENT FEATURES (step/spike behaviour), then the
    #    COMPARATIVE detector that flags operations unusual vs the sensor's own
    #    other operations (robust z, leave-one-out, confidence-tiered)
    #  - per-operation summaries feed the across-operation detectors
    for tag, seg_list in segments_by_tag.items():
        # whether this signal is inherently noisy (affects oscillation trust)
        noisy = cfg.apply_noise_gate and gate.is_noisy(tag)
        within_cfg = cfg.within  # step/spike already off by default

        # sensor global range across all its operations (for comparable
        # large-step thresholds in event features)
        all_v = np.concatenate([v for _, _, v in seg_list]) if seg_list else np.array([])
        global_range = float(np.ptp(all_v)) if all_v.size else 0.0

        summaries: list[OpSummary] = []
        feats: list[OperationEventFeatures] = []
        for op, ts, v in seg_list:
            # whole-op shape flags (flatline always; oscillation suppressed when
            # the signal is inherently noisy, since "always oscillating" noise is
            # not a fault)
            seg_cfg = within_cfg
            if noisy:
                seg_cfg = replace(within_cfg, oscillation_enabled=False)
            result.within_findings.extend(
                analyze_segment(tag, op.index, ts, v, seg_cfg)
            )

            # per-operation event features (step/spike behaviour)
            ef = extract_event_features(
                tag, op.index, ts, v, op.duration_minutes,
                global_range=global_range, cfg=cfg.events,
            )
            if ef is not None:
                feats.append(ef)

            s = summarize_sensor_in_op(tag, op, ts, v)
            if s is not None:
                summaries.append(s)

        result.event_features[tag] = feats
        result.summaries[tag] = summaries

        # comparative operation-level detection on the event features, using a
        # duration-similarity-weighted baseline (durations aligned to feats)
        feat_durations = [
            next((o.duration_minutes for o in ops if o.index == ef.operation_index), float("nan"))
            for ef in feats
        ]
        result.comparative_findings.extend(
            detect_comparative_anomalies(
                tag, feats, cfg.comparative,
                baseline_mode=cfg.baseline_mode, durations=feat_durations,
            )
        )

        # across-operation summary detectors (level shift, drift, fluctuation)
        result.across_findings.extend(analyze_summaries(tag, summaries, cfg.across))

        kind = classify_tag(tag)
        if kind == SignalKind.VALVE:
            base, role = _valve_base_and_role(tag)
            if role == "cmd":
                valve_cmd[base] = summaries
            elif role == "fb":
                valve_fb[base] = summaries

    # valve command/feedback pairing
    for base in set(valve_cmd) & set(valve_fb):
        result.across_findings.extend(
            detect_valve_mismatch(
                valve_cmd[base], valve_fb[base], cfg.across,
                tag_label=map_signal_name(base) or base,
            )
        )

    # aggregate point-level within-op findings into per-(signal,op,detector)
    result.aggregated_within = aggregate_within_findings(result.within_findings)

    # ---- common-mode disturbance detection per operation ----
    # (many hydraulic sensors moving together => possible vessel motion/sloshing
    #  /process, not a single-sensor fault). Surfaced as an explicit human-facing
    #  mini-flag (never silent), since the human must make the final call.
    for op in ops:
        intensities = collect_hydraulic_intensities(op.index, result.event_features)
        cm = detect_common_mode(op.index, intensities, cfg.common_mode)
        result.common_mode[op.index] = cm
        if cm.is_common_mode:
            result.common_mode_flags.append(CommonModeMiniFlag(
                operation_index=op.index,
                n_signals=len(cm.participating_signals),
                signals=[map_signal_name(t) or t for t in cm.participating_signals],
                note=(f"Operation {op.index}: {len(cm.participating_signals)} "
                      f"hydraulic sensors show elevated movement together. This "
                      f"may reflect vessel motion, sloshing, or a process-wide "
                      f"transient rather than a single-sensor fault - flagged for "
                      f"your review (cause not asserted)."),
            ))

    # ---- alarm correlation: parse alarms, correlate to operations ----
    alarms_df = None
    contexts: dict = {}
    if cfg.use_alarms and inv.alarm_dir:
        try:
            alarms_df = parse_alarm_tree(inv.alarm_dir,
                                         window_start=window_start,
                                         window_end=window_end)
        except Exception:
            alarms_df = None
        result.alarms = alarms_df

        base_findings = findings_to_dataframe(result)
        flagged_by_op = flagged_signals_from_findings(base_findings)
        contexts = correlate_alarms_to_operations(
            ops, alarms_df if alarms_df is not None else pd.DataFrame(),
            flagged_by_op, config=cfg.correlation,
        )
        result.alarm_contexts = contexts
        result.adjusted_findings = apply_alarm_adjustments(base_findings, contexts)

    # ---- Stage 2: physical-context interpretation of all findings ----
    result.interpreted_findings = _interpret_all_findings(result, ops, contexts, cfg)

    return result


def _interpret_all_findings(
    result: "AnalysisResult",
    ops: list,
    contexts: dict,
    cfg: EngineConfig,
) -> pd.DataFrame:
    """Run every finding through the interpretation layer (Stage 2)."""
    # build per-operation context objects
    op_by_index = {o.index: o for o in ops}
    n_ops = len(ops)

    def ctx_for(op_idx: Optional[int]) -> Optional[OperationContext]:
        if op_idx is None or op_idx not in op_by_index:
            return None
        o = op_by_index[op_idx]
        cm = result.common_mode.get(op_idx)
        alarm_ctx = contexts.get(op_idx)
        return OperationContext(
            operation_index=op_idx,
            duration_minutes=o.duration_minutes,
            is_active_flow=True,  # operations are detected from activity, so active
            is_duration_outlier=(alarm_ctx.is_duration_outlier if alarm_ctx else False),
            is_common_mode=(cm.is_common_mode if cm else False),
            common_mode_signals=(cm.participating_signals if cm else []),
            n_operations_total=n_ops,
        )

    def alarm_match(tag: str, op_idx: Optional[int]) -> bool:
        if op_idx is None:
            return False
        actx = contexts.get(op_idx)
        if not actx:
            return False
        return bool(subsystems_for_tag(tag) & actx.critical_subsystems)

    rows = []

    # signal-loss findings first (strongest, never downgraded)
    for slf in result.signal_loss_findings:
        interp = interpret_finding(
            detector="signal_loss", tag=slf.tag, signal_name=slf.signal,
            operation="-", raw_severity=0.9, ctx=None,
            corroborated_by_alarm=False, is_signal_loss=True,
            cfg=cfg.interpretation,
        )
        rows.append(_interp_row(interp, scope="signal-loss"))

    # comparative findings
    for f in result.comparative_findings:
        op_idx = f.operation_index
        interp = interpret_finding(
            detector="comparative", tag=f.tag,
            signal_name=map_signal_name(f.tag) or f.tag,
            operation=str(op_idx), raw_severity=f.severity, ctx=ctx_for(op_idx),
            corroborated_by_alarm=alarm_match(f.tag, op_idx),
            cfg=cfg.interpretation,
        )
        rows.append(_interp_row(interp, scope="operation"))

    # aggregated within-op findings (flatline, oscillation)
    for a in result.aggregated_within:
        op_idx = a.operation_index
        interp = interpret_finding(
            detector=a.detector, tag=a.tag,
            signal_name=map_signal_name(a.tag) or a.tag,
            operation=str(op_idx), raw_severity=a.max_severity, ctx=ctx_for(op_idx),
            corroborated_by_alarm=alarm_match(a.tag, op_idx),
            cfg=cfg.interpretation,
        )
        rows.append(_interp_row(interp, scope="within-op"))

    # across-operation findings (drift, level_shift, fluctuation)
    for f in result.across_findings:
        interp = interpret_finding(
            detector=f.detector, tag=f.tag,
            signal_name=map_signal_name(f.tag) or f.tag,
            operation=", ".join(map(str, f.operation_indices[:6])),
            raw_severity=f.severity, ctx=None,
            corroborated_by_alarm=False,
            cfg=cfg.interpretation,
        )
        rows.append(_interp_row(interp, scope="across-op"))

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("severity", ascending=False).reset_index(drop=True)
    return df


def _interp_row(interp: InterpretedFinding, scope: str) -> dict:
    return {
        "scope": scope,
        "detector": interp.detector,
        "signal": interp.signal,
        "tag": interp.tag,
        "operation": interp.operation,
        "status": interp.status.value,
        "severity": interp.severity,
        "raw_severity": interp.raw_severity,
        "corroborated": interp.corroborated_by_alarm,
        "interpretation": interp.interpretation,
    }


def _valve_base_and_role(tag: str) -> tuple[str, Optional[str]]:
    """Split a valve tag into its base id and command/feedback role."""
    t = tag.upper()
    if "CMD" in t or "COMMAND" in t:
        base = t.replace("_CMD", "").replace("CMD", "").replace("_COMMAND", "")
        return base, "cmd"
    if "FEEDBACK" in t or "FEEBACK" in t or "_FB" in t:
        base = (t.replace("_FEEDBACK", "").replace("FEEDBACK", "")
                 .replace("_FEEBACK", "").replace("FEEBACK", "").replace("_FB", ""))
        return base, "fb"
    return t, None


def findings_to_dataframe(result: AnalysisResult) -> pd.DataFrame:
    """Flatten comparative + aggregated + across findings into one ranked table."""
    rows = []
    for f in result.comparative_findings:
        rows.append({
            "scope": "operation", "detector": "comparative",
            "signal": map_signal_name(f.tag) or f.tag, "tag": f.tag,
            "operation": str(f.operation_index), "count": len(f.triggered_features),
            "confidence": f.confidence.value,
            "severity": round(f.severity, 3),
            "description": f.description,
        })
    for a in result.aggregated_within:
        rows.append({
            "scope": "within-op", "detector": a.detector,
            "signal": map_signal_name(a.tag) or a.tag, "tag": a.tag,
            "operation": str(a.operation_index), "count": a.count,
            "confidence": "",
            "severity": round(a.max_severity, 3),
            "description": a.description,
        })
    for f in result.across_findings:
        rows.append({
            "scope": "across-op", "detector": f.detector,
            "signal": map_signal_name(f.tag) or f.tag, "tag": f.tag,
            "operation": ", ".join(map(str, f.operation_indices[:10])),
            "count": 1, "confidence": "",
            "severity": round(f.severity, 3),
            "description": f.description,
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("severity", ascending=False).reset_index(drop=True)
    return df
