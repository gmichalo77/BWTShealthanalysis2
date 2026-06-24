"""
Sensor expectation registry.

Stage 2 of the detection pipeline (raw detection -> physical interpretation ->
corroboration) needs to know, for each kind of sensor, what behaviour is
physically expected during an operation. This lets the interpretation layer ask
the right question:

    not "did this signal vary?"
    but "SHOULD this kind of signal have varied, in this context?"

The registry is deliberately FAMILY-level and minimal. We encode only
physically-defensible expectations grounded in the manuals, the confirmed units,
and the data we actually observed - not an elaborate per-tag rule set full of
assumptions we cannot validate. Each family carries:

  dynamics          : how the signal normally behaves during an active operation
                        DYNAMIC   - should move/respond (pressure, flow)
                        STABLE    - normally near-constant even when healthy
                                    (temperature over a short op)
                        AMBIGUOUS - could be stable or vary for benign reasons
                                    (conductivity: depends on water source)
                        MODE_DEP  - depends on whether this subsystem/side is
                                    actually commanded active (valves, electrical)
  flatline_meaning  : how to treat a flatline finding for this family
  hydraulic         : whether the signal responds to water pressure/flow and so
                        can participate in common-mode (ship-motion/sloshing)
                        disturbances
  environment_sensitive : whether across-operation differences may reflect the
                        environment (sea area, season) rather than the equipment
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .signal_reference import SignalKind, classify_tag


class Dynamics(str, Enum):
    DYNAMIC = "dynamic"        # expected to move during an active operation
    STABLE = "stable"          # normally near-constant even when healthy
    AMBIGUOUS = "ambiguous"    # benign reasons for either
    MODE_DEPENDENT = "mode_dependent"  # depends on whether subsystem is active


class FlatlineMeaning(str, Enum):
    SUSPICIOUS_IF_ACTIVE = "suspicious_if_active"  # flat is bad if op is active
    USUALLY_BENIGN = "usually_benign"              # flat is usually fine
    AMBIGUOUS = "ambiguous"                        # needs corroboration
    CHECK_COMMAND = "check_command"                # compare to its command signal


@dataclass(frozen=True)
class SensorExpectation:
    family: str
    dynamics: Dynamics
    flatline_meaning: FlatlineMeaning
    hydraulic: bool
    environment_sensitive: bool
    note: str = ""


# Family-level expectations keyed by SignalKind.
EXPECTATIONS: dict[SignalKind, SensorExpectation] = {
    SignalKind.PRESSURE: SensorExpectation(
        "pressure", Dynamics.DYNAMIC, FlatlineMeaning.SUSPICIOUS_IF_ACTIVE,
        hydraulic=True, environment_sensitive=False,
        note="should respond to pump/valve activity; flat during active flow is "
             "suspicious; mild negative = valid vacuum; -3.5 floor = signal loss",
    ),
    SignalKind.DIFF_PRESSURE: SensorExpectation(
        "diff_pressure", Dynamics.DYNAMIC, FlatlineMeaning.SUSPICIOUS_IF_ACTIVE,
        hydraulic=True, environment_sensitive=False,
        note="rises as filter clogs; responds to flow",
    ),
    SignalKind.FLOW_METER: SensorExpectation(
        "flow", Dynamics.DYNAMIC, FlatlineMeaning.SUSPICIOUS_IF_ACTIVE,
        hydraulic=True, environment_sensitive=False,
        note="FM_1 should respond when pumping; flat during active op is suspicious",
    ),
    SignalKind.FLOW_SWITCH: SensorExpectation(
        "flow_switch", Dynamics.MODE_DEPENDENT, FlatlineMeaning.AMBIGUOUS,
        hydraulic=True, environment_sensitive=False,
        note="m/s in some installs, on/off (cell-full) in others; interpret by data",
    ),
    SignalKind.TEMPERATURE: SensorExpectation(
        "temperature", Dynamics.STABLE, FlatlineMeaning.USUALLY_BENIGN,
        hydraulic=False, environment_sensitive=True,
        note="seawater temp changes slowly; flat over a short op is usually "
             "normal; differs by sea area/season across operations",
    ),
    SignalKind.CONDUCTIVITY: SensorExpectation(
        "conductivity", Dynamics.AMBIGUOUS, FlatlineMeaning.AMBIGUOUS,
        hydraulic=False, environment_sensitive=True,
        note="salinity depends on water source (fresh/brackish/sea); "
             "across-operation differences may be different ports, not faults",
    ),
    SignalKind.TRO: SensorExpectation(
        "tro", Dynamics.MODE_DEPENDENT, FlatlineMeaning.AMBIGUOUS,
        hydraulic=False, environment_sensitive=False,
        note="must be read with dosing/flow/system mode; only meaningful when "
             "disinfection is active",
    ),
    SignalKind.HYDROGEN: SensorExpectation(
        "hydrogen", Dynamics.AMBIGUOUS, FlatlineMeaning.AMBIGUOUS,
        hydraulic=False, environment_sensitive=False,
        note="safety-relevant; may be stable normally; abnormal levels matter",
    ),
    SignalKind.VALVE: SensorExpectation(
        "valve", Dynamics.MODE_DEPENDENT, FlatlineMeaning.CHECK_COMMAND,
        hydraulic=False, environment_sensitive=False,
        note="feedback flat is normal if command is also flat; suspicious only "
             "if command changes but feedback does not",
    ),
    SignalKind.VOLTAGE: SensorExpectation(
        "electrical", Dynamics.MODE_DEPENDENT, FlatlineMeaning.AMBIGUOUS,
        hydraulic=False, environment_sensitive=False,
        note="depends on whether that transformer/side is actually energised",
    ),
    SignalKind.CURRENT: SensorExpectation(
        "electrical", Dynamics.MODE_DEPENDENT, FlatlineMeaning.AMBIGUOUS,
        hydraulic=False, environment_sensitive=False,
        note="depends on whether that cell/side is actually active",
    ),
    SignalKind.DOSING: SensorExpectation(
        "dosing", Dynamics.MODE_DEPENDENT, FlatlineMeaning.AMBIGUOUS,
        hydraulic=False, environment_sensitive=False,
        note="dosing rate; meaningful only when dosing is active",
    ),
    SignalKind.RPM: SensorExpectation(
        "rpm", Dynamics.DYNAMIC, FlatlineMeaning.SUSPICIOUS_IF_ACTIVE,
        hydraulic=False, environment_sensitive=False,
    ),
    SignalKind.HOURS: SensorExpectation(
        "hours", Dynamics.STABLE, FlatlineMeaning.USUALLY_BENIGN,
        hydraulic=False, environment_sensitive=False,
        note="monotonic counter; flatness expected",
    ),
    SignalKind.OTHER: SensorExpectation(
        "other", Dynamics.AMBIGUOUS, FlatlineMeaning.AMBIGUOUS,
        hydraulic=False, environment_sensitive=False,
    ),
}


def expectation_for_tag(tag: str) -> SensorExpectation:
    return EXPECTATIONS.get(classify_tag(tag), EXPECTATIONS[SignalKind.OTHER])


def is_hydraulic(tag: str) -> bool:
    """True if the signal responds to water pressure/flow (can show common-mode
    ship-motion/sloshing disturbance)."""
    return expectation_for_tag(tag).hydraulic


def is_environment_sensitive(tag: str) -> bool:
    """True if across-operation differences may reflect environment (sea area,
    season) rather than equipment."""
    return expectation_for_tag(tag).environment_sensitive
