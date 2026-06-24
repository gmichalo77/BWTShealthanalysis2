"""
Signal reference: the single source of truth about what each signal *means*.

Everything here is grounded in two authoritative sources:
  1. The ERMA FIRST vendor manuals (sensor calibration doc, salinity/conductivity
     table, TRO parameters) - for units and operating ranges.
  2. The supervisor's confirmations (Q&A notes) - for units, the quality-code
     meaning, and the crucial 4-20 mA signalling convention.

It also reuses ERMA's own friendly-name mapping (from the parsing.py they shared)
so this application speaks the same language as their existing tooling.

------------------------------------------------------------------------------
KEY DOMAIN FACTS (confirmed)
------------------------------------------------------------------------------
* Sensors signal over 4-20 mA, NOT 0-20 mA. This is deliberate: it makes a
  broken wire / lost signal (0 mA) distinguishable from a legitimate zero
  reading.  When 0 mA is scaled into engineering units it produces a
  characteristic NEGATIVE value (e.g. a pressure reading of about -3.5 bar).
  Such a value is therefore NOT noise to discard - it is a FLAG meaning
  "communication cut / wire fault".  See `looks_like_signal_loss`.

* Pressure is GAUGE pressure in bar: 0 = atmospheric, -0.2 = 0.2 bar below
  atmospheric (a real vacuum/suction reading, NOT an error).  So mildly negative
  pressures are physically valid; only the large-negative 4-20 mA underflow
  indicates signal loss.

* Quality codes:  1 = OK;  0 and 2 = fault (discard).
  DataVolt textual quality: "Good" = OK; anything else = bad.

* Units (supervisor-confirmed):
      Pressure (PIT)          bar (gauge)
      Differential pressure   bar
      Temperature             degC
      TRO                     ppm
      Conductivity (SMD)      mS/cm
      Hydrogen (H2)           %
      Valve cmd/feedback      %         (0% closed -> 100% open)
      Flow meter (FM_1)       (volumetric; treat as the real flow measurement)
      Flow switch             m/s in some installs; on/off (cell-full) in others
                              -> let the data decide per-signal (analogue vs binary)
      Transformer voltage     V
      Transformer current     A
      Operating hours         hours (counter)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ---------------------------------------------------------------------------
# Quality (supervisor-confirmed mapping)
# ---------------------------------------------------------------------------

# Numeric quality codes from data-retrieval exports.
QUALITY_OK_CODES = {"1"}
QUALITY_FAULT_CODES = {"0", "2"}

# Textual quality from DataVolt exports.
QUALITY_OK_WORDS = {"good"}


def quality_is_ok(raw: str) -> bool:
    """
    True if a raw quality token means the reading is valid.

    Rule (confirmed): numeric 1 = OK, 0/2 = fault; textual 'Good' = OK,
    anything else = bad.
    """
    t = (raw or "").strip().strip('"').lower()
    if t in QUALITY_OK_WORDS:
        return True
    if t in {c.lower() for c in QUALITY_OK_CODES}:
        return True
    return False


# ---------------------------------------------------------------------------
# Signal categories
# ---------------------------------------------------------------------------

class SignalKind(str, Enum):
    PRESSURE = "pressure"
    DIFF_PRESSURE = "diff_pressure"
    TEMPERATURE = "temperature"
    TRO = "tro"
    CONDUCTIVITY = "conductivity"
    HYDROGEN = "hydrogen"
    VALVE = "valve"
    FLOW_METER = "flow_meter"
    FLOW_SWITCH = "flow_switch"
    VOLTAGE = "voltage"
    CURRENT = "current"
    DOSING = "dosing"
    HOURS = "hours"
    RPM = "rpm"
    OTHER = "other"


@dataclass(frozen=True)
class SignalSpec:
    """Reference metadata for one logical signal type."""
    kind: SignalKind
    unit: str
    # Plausible physical operating range in engineering units (for sanity /
    # out-of-range flagging). None where not meaningfully bounded.
    op_min: Optional[float] = None
    op_max: Optional[float] = None
    # Whether this signal is delivered over a 4-20 mA analogue loop and thus can
    # exhibit the negative "signal loss" underflow.
    is_4_20ma: bool = False
    # Typical value that indicates 4-20 mA signal loss (below this => wire cut).
    # Pressure underflow lands near -3.5 bar per the supervisor's example.
    signal_loss_below: Optional[float] = None
    notes: str = ""


# Per-kind reference specs. Operating ranges are deliberately generous; they
# exist to catch gross out-of-range / signal-loss values, not to second-guess
# normal operation (the supervisor warned against over-eager flagging).
SIGNAL_SPECS: dict[SignalKind, SignalSpec] = {
    SignalKind.PRESSURE: SignalSpec(
        SignalKind.PRESSURE, "bar", op_min=-1.0, op_max=10.0,
        is_4_20ma=True, signal_loss_below=-1.5,
        notes="gauge pressure; 0=atm, small negative=vacuum is valid; "
              "large negative (~-3.5) = 4-20mA signal loss",
    ),
    SignalKind.DIFF_PRESSURE: SignalSpec(
        SignalKind.DIFF_PRESSURE, "bar", op_min=-1.0, op_max=10.0,
        is_4_20ma=True, signal_loss_below=-1.5,
        notes="differential pressure across filter; rising trend => clogging",
    ),
    SignalKind.TEMPERATURE: SignalSpec(
        SignalKind.TEMPERATURE, "degC", op_min=-2.0, op_max=50.0,
        is_4_20ma=True, signal_loss_below=-10.0,
        notes="operational limits ~0-40 degC per manual",
    ),
    SignalKind.TRO: SignalSpec(
        SignalKind.TRO, "ppm", op_min=0.0, op_max=12.0,
        is_4_20ma=True, signal_loss_below=-0.5,
        notes="4-20mA mapped to 0-12 ppm; sampled every 60s; fluctuates",
    ),
    SignalKind.CONDUCTIVITY: SignalSpec(
        SignalKind.CONDUCTIVITY, "mS/cm", op_min=0.0, op_max=70.0,
        is_4_20ma=True, signal_loss_below=-1.0,
        notes="seawater ~50 mS/cm at 25 degC",
    ),
    SignalKind.HYDROGEN: SignalSpec(
        SignalKind.HYDROGEN, "%", op_min=0.0, op_max=100.0,
        is_4_20ma=True, signal_loss_below=-1.0,
        notes="% of LEL; safety-relevant",
    ),
    SignalKind.VALVE: SignalSpec(
        SignalKind.VALVE, "%", op_min=0.0, op_max=100.0,
        is_4_20ma=True, signal_loss_below=-1.0,
        notes="0% closed -> 100% open; cmd vs feedback comparison detects "
              "stuck/slow valves; older systems may have feedback only",
    ),
    SignalKind.FLOW_METER: SignalSpec(
        SignalKind.FLOW_METER, "m3/h", op_min=0.0, op_max=None,
        is_4_20ma=True, signal_loss_below=-1.0,
        notes="FM_1 only is the real flow measurement (per supervisor)",
    ),
    SignalKind.FLOW_SWITCH: SignalSpec(
        SignalKind.FLOW_SWITCH, "m/s", op_min=None, op_max=None,
        is_4_20ma=False,
        notes="m/s in some installs; on/off (cell-full) in others - decide "
              "per-signal from data (analogue vs binary)",
    ),
    SignalKind.VOLTAGE: SignalSpec(
        SignalKind.VOLTAGE, "V", op_min=0.0, op_max=None,
        notes="transformer/rectifier voltage; used to detect operation windows",
    ),
    SignalKind.CURRENT: SignalSpec(
        SignalKind.CURRENT, "A", op_min=0.0, op_max=None,
        notes="transformer/rectifier current (amperage cell)",
    ),
    SignalKind.DOSING: SignalSpec(
        SignalKind.DOSING, "", op_min=0.0, op_max=None,
        notes="dosing rate (neutralisation / disinfection)",
    ),
    SignalKind.HOURS: SignalSpec(
        SignalKind.HOURS, "h", op_min=0.0, op_max=None,
        notes="monotonic operating-hour counter (ballast/deballast)",
    ),
    SignalKind.RPM: SignalSpec(
        SignalKind.RPM, "rpm", op_min=0.0, op_max=None,
    ),
    SignalKind.OTHER: SignalSpec(SignalKind.OTHER, ""),
}


# ---------------------------------------------------------------------------
# Tag -> kind classification
#   Pattern-based, derived from the observed tags and ERMA's alias map. Order
#   matters: more specific patterns first.
# ---------------------------------------------------------------------------

_KIND_PATTERNS: list[tuple[re.Pattern, SignalKind]] = [
    (re.compile(r"DIFF_PRESS|DPT", re.I), SignalKind.DIFF_PRESSURE),
    (re.compile(r"\bPIT_?\d|\bPI_?[T]?\d|P_IN|P_OUT", re.I), SignalKind.PRESSURE),
    (re.compile(r"TEMP|(^|_)T\d", re.I), SignalKind.TEMPERATURE),
    (re.compile(r"TRO", re.I), SignalKind.TRO),
    (re.compile(r"SMD|CONDUCT", re.I), SignalKind.CONDUCTIVITY),
    (re.compile(r"(^|_)H2(_|$)|HYDROGEN", re.I), SignalKind.HYDROGEN),
    (re.compile(r"(^|_)V\d|VALVE|_CMD|_FEEDBACK|_FEEBACK|FCV", re.I), SignalKind.VALVE),
    (re.compile(r"FM_?\d|FLOW_METER|Q_IN", re.I), SignalKind.FLOW_METER),
    (re.compile(r"FLOW_SWITCH", re.I), SignalKind.FLOW_SWITCH),
    (re.compile(r"VOLT", re.I), SignalKind.VOLTAGE),
    (re.compile(r"AMP|AMPER|CURRENT", re.I), SignalKind.CURRENT),
    (re.compile(r"DOSING|(^|_)DP\d", re.I), SignalKind.DOSING),
    (re.compile(r"HOUR", re.I), SignalKind.HOURS),
    (re.compile(r"RPM", re.I), SignalKind.RPM),
]


def classify_tag(tag: str) -> SignalKind:
    """Map a raw tag name (or ERMA friendly name) to a SignalKind."""
    for pat, kind in _KIND_PATTERNS:
        if pat.search(tag):
            return kind
    return SignalKind.OTHER


def spec_for_tag(tag: str) -> SignalSpec:
    return SIGNAL_SPECS[classify_tag(tag)]


# ---------------------------------------------------------------------------
# 4-20 mA signal-loss detection  (the key insight from the supervisor)
# ---------------------------------------------------------------------------

def looks_like_signal_loss(tag: str, value: float) -> bool:
    """
    True if `value` indicates a 4-20 mA communication loss (cut wire / lost
    signal) rather than a real reading.

    The sensor's live range is carried on 4-20 mA. A lost signal collapses to
    0 mA which, once scaled, underflows to a characteristic negative value well
    below any physically meaningful reading. We flag values below the per-kind
    `signal_loss_below` threshold.

    IMPORTANT: this is a FLAG condition (a detected fault), not a reason to
    silently drop the row. Callers should record it as a signal-loss event.
    """
    spec = spec_for_tag(tag)
    if not spec.is_4_20ma or spec.signal_loss_below is None:
        return False
    return value < spec.signal_loss_below


def is_out_of_operating_range(tag: str, value: float) -> bool:
    """
    True if `value` is outside the plausible physical operating range for its
    kind (and is not already a signal-loss underflow). Generous bounds: this is
    for gross errors, not normal-operation variation.
    """
    spec = spec_for_tag(tag)
    if looks_like_signal_loss(tag, value):
        return False  # classified separately as signal loss
    if spec.op_min is not None and value < spec.op_min:
        return True
    if spec.op_max is not None and value > spec.op_max:
        return True
    return False


# ---------------------------------------------------------------------------
# A/B side handling
# ---------------------------------------------------------------------------

_SIDE_RE = re.compile(r"_([AB])_SIDE_([AB])$|_([AB])$", re.I)


def parse_side(tag: str) -> Optional[str]:
    """
    Extract redundant-train side ('A'/'B') from a tag if present.

    Many tags carry an A/B-side suffix denoting redundant trains (the supervisor
    confirmed both sides should be analysed). Returns the side letter or None.
    """
    m = _SIDE_RE.search(tag)
    if not m:
        return None
    return (m.group(1) or m.group(3) or "").upper() or None
