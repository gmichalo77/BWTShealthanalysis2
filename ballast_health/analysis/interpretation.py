"""
Interpretation layer (Stage 2: physical-context interpretation).

The detectors (Stage 1) report FACTS: "PIT1 flatlined in operation 3",
"H2 oscillated", "FM_1 had many steps". This layer decides what those facts
MEAN, given:

  * the sensor's physical expectation (sensor_expectations.py) - should this
    kind of signal have been flat / dynamic here?
  * the operation context - was the system actively flowing? how long was it?
  * common-mode results - did many hydraulic sensors move together (possible
    vessel motion / sloshing) rather than this one sensor alone?
  * environment sensitivity - could an across-operation difference be a
    different sea area rather than a fault?

It outputs an InterpretedFinding with an adjusted severity and a plain-language
interpretation, plus a status that is richer than live/dead or fault/not-fault:

  EXPECTED            - behaviour is normal for this sensor/context (severity ~0)
  BENIGN_EXPLAINED    - flagged, but explained (stable-by-nature, common-mode,
                        different water, not-exercised) -> low severity
  SUSPICIOUS          - behaviour is unexpected for this sensor/context -> keep
  LIKELY_FAULT        - unexpected AND corroborated (alarm/quality/signal-loss)
  SIGNAL_LOSS         - 4-20 mA broken-wire pattern (strong, never downgraded)
  INSUFFICIENT_DATA   - not enough operations/samples to judge

This is the "critical thinking" layer: it stops the tool saying
"this looks weird, therefore fault" and makes it say
"this looks unusual, and here is whether it is likely meaningful or explainable".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .sensor_expectations import (
    Dynamics, FlatlineMeaning, expectation_for_tag, is_environment_sensitive,
)
from .signal_reference import classify_tag, SignalKind


class FindingStatus(str, Enum):
    EXPECTED = "expected"
    BENIGN_EXPLAINED = "benign_explained"
    SUSPICIOUS = "suspicious"
    LIKELY_FAULT = "likely_fault"
    SIGNAL_LOSS = "signal_loss"
    INSUFFICIENT_DATA = "insufficient_data"


@dataclass
class OperationContext:
    """Physical context for one operation, used to interpret findings."""
    operation_index: int
    duration_minutes: float
    is_active_flow: bool = True          # was the system actively pumping?
    is_duration_outlier: bool = False
    is_common_mode: bool = False
    common_mode_signals: list = field(default_factory=list)
    n_operations_total: int = 0


@dataclass
class InterpretedFinding:
    detector: str
    tag: str
    signal: str
    operation: str
    raw_severity: float
    severity: float
    status: FindingStatus
    interpretation: str
    corroborated_by_alarm: bool = False


@dataclass
class InterpretationConfig:
    # severity multipliers per outcome
    benign_damping: float = 0.3
    common_mode_damping: float = 0.5
    # below this many operations, comparative findings are insufficient-data
    min_ops_for_comparative: int = 3


def interpret_finding(
    *,
    detector: str,
    tag: str,
    signal_name: str,
    operation: str,
    raw_severity: float,
    ctx: Optional[OperationContext],
    corroborated_by_alarm: bool = False,
    is_signal_loss: bool = False,
    cfg: Optional[InterpretationConfig] = None,
) -> InterpretedFinding:
    """Interpret one raw finding into a context-aware InterpretedFinding."""
    cfg = cfg or InterpretationConfig()
    exp = expectation_for_tag(tag)
    sev = raw_severity
    status = FindingStatus.SUSPICIOUS
    bits: list[str] = []

    # --- signal loss is the strongest, never downgraded -----------------
    if is_signal_loss or ("signal" in detector.lower() and "loss" in detector.lower()):
        return InterpretedFinding(
            detector, tag, signal_name, operation,
            raw_severity, max(sev, 0.85), FindingStatus.SIGNAL_LOSS,
            "4-20 mA broken-wire / signal-loss pattern - strong fault evidence, "
            "not downgraded by context.",
            corroborated_by_alarm,
        )

    # --- flatline: interpret against the sensor's expectation -----------
    if detector == "flatline":
        meaning = exp.flatline_meaning
        if meaning is FlatlineMeaning.USUALLY_BENIGN:
            sev *= cfg.benign_damping
            status = FindingStatus.BENIGN_EXPLAINED
            bits.append(f"{exp.family} is normally stable; a flat reading here "
                        f"is usually benign")
        elif meaning is FlatlineMeaning.CHECK_COMMAND:
            # valve feedback flat is only suspicious if its command moved - we
            # cannot see the command here, so mark ambiguous/low unless alarm
            if corroborated_by_alarm:
                status = FindingStatus.LIKELY_FAULT
                bits.append("valve feedback flat AND corroborating alarm")
            else:
                sev *= cfg.benign_damping
                status = FindingStatus.BENIGN_EXPLAINED
                bits.append("valve feedback flat may be normal if the command "
                            "was also constant")
        elif meaning is FlatlineMeaning.SUSPICIOUS_IF_ACTIVE:
            if ctx and ctx.is_active_flow:
                status = (FindingStatus.LIKELY_FAULT if corroborated_by_alarm
                          else FindingStatus.SUSPICIOUS)
                bits.append(f"{exp.family} flat during active operation - it "
                            f"should respond to flow")
            else:
                sev *= cfg.benign_damping
                status = FindingStatus.BENIGN_EXPLAINED
                bits.append(f"{exp.family} flat, but operation may not have been "
                            f"actively flowing")
        else:  # AMBIGUOUS
            status = FindingStatus.SUSPICIOUS
            bits.append(f"{exp.family} flat - ambiguous without corroboration")

    # --- oscillation: damp if common-mode across hydraulic sensors -------
    elif detector == "oscillation":
        if ctx and ctx.is_common_mode and exp.hydraulic:
            sev *= cfg.common_mode_damping
            status = FindingStatus.BENIGN_EXPLAINED
            bits.append("multiple hydraulic sensors oscillate together - possible "
                        "common-mode disturbance (vessel motion / sloshing / "
                        "process), not a single-sensor fault")
        elif corroborated_by_alarm:
            status = FindingStatus.LIKELY_FAULT
            bits.append("oscillation with corroborating alarm")
        else:
            status = FindingStatus.SUSPICIOUS
            bits.append("localized oscillation - possible sensor/local instability")

    # --- comparative (operation unusual vs its own baseline) -------------
    elif detector == "comparative":
        if ctx and ctx.n_operations_total < cfg.min_ops_for_comparative:
            return InterpretedFinding(
                detector, tag, signal_name, operation, raw_severity,
                min(sev, 0.2), FindingStatus.INSUFFICIENT_DATA,
                "too few operations to establish a reliable baseline - reported "
                "as low-confidence informational only.",
                corroborated_by_alarm,
            )
        if ctx and ctx.is_common_mode and exp.hydraulic:
            sev *= cfg.common_mode_damping
            status = FindingStatus.BENIGN_EXPLAINED
            bits.append("unusual movement coincides with a common-mode "
                        "disturbance across hydraulic sensors")
        elif is_environment_sensitive(tag):
            if corroborated_by_alarm:
                status = FindingStatus.LIKELY_FAULT
                bits.append(f"{exp.family} differs across operations AND a "
                            f"corroborating alarm is present")
            else:
                sev *= cfg.benign_damping
                status = FindingStatus.BENIGN_EXPLAINED
                bits.append(f"{exp.family} differs across operations, but this is "
                            f"environment-sensitive (different sea area/port may "
                            f"explain it) - ambiguous without corroboration")
        elif corroborated_by_alarm:
            status = FindingStatus.LIKELY_FAULT
            bits.append("operation is statistically unusual AND a corroborating "
                        "alarm is present")
        else:
            status = FindingStatus.SUSPICIOUS
            bits.append("operation is statistically unusual for this sensor "
                        "versus its own baseline")

    # --- drift / level_shift / run_to_run_fluctuation --------------------
    elif detector in ("drift", "level_shift", "run_to_run_fluctuation"):
        if is_environment_sensitive(tag) and not corroborated_by_alarm:
            sev *= cfg.benign_damping
            status = FindingStatus.BENIGN_EXPLAINED
            bits.append(f"{exp.family} trend across operations may reflect "
                        f"changing water source/season rather than the equipment")
        elif corroborated_by_alarm:
            status = FindingStatus.LIKELY_FAULT
            bits.append("across-operation trend with corroborating alarm")
        else:
            status = FindingStatus.SUSPICIOUS
            bits.append("a sustained across-operation trend - worth attention")

    else:
        bits.append("observed unusual behaviour")

    if corroborated_by_alarm and status is FindingStatus.SUSPICIOUS:
        status = FindingStatus.LIKELY_FAULT
        bits.append("corroborated by a matching alarm")

    interpretation = "; ".join(bits) if bits else "observed unusual behaviour"
    return InterpretedFinding(
        detector, tag, signal_name, operation,
        raw_severity, round(min(max(sev, 0.0), 1.0), 3), status,
        interpretation, corroborated_by_alarm,
    )
