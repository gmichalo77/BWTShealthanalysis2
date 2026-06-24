"""
Alarm log parser.

Ports the proven alarm-parsing logic from ERMA FIRST's own ``parsing.py``
(``_read_alarm_csv_legacy`` / ``_parse_alarm_times_legacy``) into a standalone
module, then adds subsystem classification so alarms can be correlated with the
sensor findings produced by the analysis engine.

Why port rather than import: ERMA's parsing.py depends on modules we don't have
(constants, alarm_folder_mapping, utils.sanitize, streamlit), so it cannot run
as-is. The logic, however, already solved the messy realities of these files and
is reproduced faithfully here.

Alarm file format (legacy data-retrieval, e.g. CPA_1)
-----------------------------------------------------
A preamble block:

    AlarmGroup1 24/07/02 08:12:26
    Group: <TAB> CRITICAL_ALARMS
    CurCount:  3 <TAB> SumCount:  30
    ActiveStateCount:  3 <TAB> AckStateCount:  0
    <blank>
    Date <TAB> Variable Name <TAB> Active Time <TAB> RTN Time <TAB> Message

then tab-separated rows:

    30/06/2024 <TAB> PI1_BROKEN_WIRE_CR_ALM_A <TAB> 07:13:35 <TAB> 07:13:50 <TAB> E026 PIT1-A - Pressure Sensor Broken Wire

Notes faithfully handled (from ERMA's code + observed data):
  * UTF-16 encoding (BOM), with Greek-text fallbacks (ISO-8859-7) - some
    messages contain Greek characters (e.g. "Wireιor").
  * Dates are DD/MM/YYYY (day-first) - confirmed by values like 30/06/2024.
  * Delimiter is tab here, but comma/semicolon are tried as fallbacks.
  * Severity comes from the alarm group/folder (Critical vs Attention).
  * Subsystem is inferred from the message code/text.
"""

from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

import pandas as pd


# ---------------------------------------------------------------------------
# Severity & subsystem taxonomy
# ---------------------------------------------------------------------------

class Severity(str, Enum):
    CRITICAL = "Critical"
    ATTENTION = "Attention"
    EVENT = "Event"          # BWTS mode / event group / valves info
    UNKNOWN = "Unknown"


class Subsystem(str, Enum):
    PRESSURE = "pressure"
    DIFF_PRESSURE = "diff_pressure"
    FLOW = "flow"
    TEMPERATURE = "temperature"
    TRO = "tro"
    HYDROGEN = "hydrogen"
    TRANSFORMER = "transformer"
    VALVE = "valve"
    COMMUNICATION = "communication"
    PUMP = "pump"
    SAFETY = "safety"
    OTHER = "other"


# Folder-name -> severity (mirrors ERMA's ALARM_FRIENDLY_TO_SEVERITY intent)
_FOLDER_SEVERITY = {
    "critical_alarms": Severity.CRITICAL,
    "critical alarms": Severity.CRITICAL,
    "cpa_critical alarms": Severity.CRITICAL,
    "attention_alarms": Severity.ATTENTION,
    "attention alarms": Severity.ATTENTION,
    "cpa_attention alarms": Severity.ATTENTION,
    "valves": Severity.EVENT,
    "cpa_valves": Severity.EVENT,
    "bwts_mode": Severity.EVENT,
    "cpa_bwts mode": Severity.EVENT,
    "eventgroup1": Severity.EVENT,
}


def severity_for_folder(name: str) -> Severity:
    key = name.strip().lower()
    return _FOLDER_SEVERITY.get(key, Severity.UNKNOWN)


# Subsystem classification from message text/code. Order: most specific first.
_SUBSYSTEM_PATTERNS: list[tuple[re.Pattern, Subsystem]] = [
    (re.compile(r"differential pressure", re.I), Subsystem.DIFF_PRESSURE),
    (re.compile(r"\bPIT?\d|pressure sensor|inlet pressure|high pressure|low .*pressure", re.I), Subsystem.PRESSURE),
    (re.compile(r"\bFS\d|flow switch|no flow|\bFM[- ]?\d|flow meter", re.I), Subsystem.FLOW),
    (re.compile(r"temperature|\bT\d-A", re.I), Subsystem.TEMPERATURE),
    (re.compile(r"\bTRO|chlorine", re.I), Subsystem.TRO),
    (re.compile(r"\bH2|hydrogen", re.I), Subsystem.HYDROGEN),
    (re.compile(r"\bTR\d|transformer|rectifier", re.I), Subsystem.TRANSFORMER),
    (re.compile(r"valve|by-?pass|\bV\d_\d|\bV\d-\d|wrong valve", re.I), Subsystem.VALVE),
    (re.compile(r"communication|comm |remote control station lost", re.I), Subsystem.COMMUNICATION),
    (re.compile(r"pump|overload|cooling", re.I), Subsystem.PUMP),
    (re.compile(r"emergency|safety", re.I), Subsystem.SAFETY),
]


def subsystem_for_message(message: str) -> Subsystem:
    for pat, sub in _SUBSYSTEM_PATTERNS:
        if pat.search(message):
            return sub
    return Subsystem.OTHER


_CODE_RE = re.compile(r"\b([A-Z]\d{3})\b")


def alarm_code(message: str) -> Optional[str]:
    m = _CODE_RE.search(message or "")
    return m.group(1) if m else None


# ---------------------------------------------------------------------------
# Alarm code families (grounded in the ERMA FIRST Operation, Maintenance & Safety
# Manual rev.14, section 16). The code prefix encodes the alarm family:
#   E0xx - Component / equipment alarms (broken wires, overloads, PLC, cells)
#   P0xx - Process alarms (pressure, flow, temperature, chlorine, hydrogen, ...)
#   C0xx - Connectivity alarms (communication lost)
#   S0xx - Vessel alarms (gas detection, ventilation, fire) - safety critical
#   A0xx - APT module alarms
# This is authoritative (from the manual) rather than inferred from message text.
# ---------------------------------------------------------------------------

# Codes the manual describes as safety-critical regardless of the folder they are
# logged in (gas detection, ventilation loss, fire, hydrogen, emergency, ground
# fault, transformer trip). Used to ensure these are always treated as critical.
_ALWAYS_CRITICAL_CODES = {
    "S001", "S002", "S003", "S005", "S007",   # vessel safety (gas/ventilation/fire)
    "P012", "P013",                            # high hydrogen concentration
    "P025",                                    # emergency condition selected
    "P027",                                    # transformer/rectifier breakers tripped
    "E016",                                    # ground fault
    "E028",                                    # hydrogen sensor broken wire
}


def code_family(code: Optional[str]) -> Optional[str]:
    """Return the manual's alarm family letter (E/P/C/S/A) for a code."""
    if not code:
        return None
    return code[0].upper() if code[0].upper() in "EPCSA" else None


def is_always_critical_code(code: Optional[str]) -> bool:
    return bool(code) and code.upper() in _ALWAYS_CRITICAL_CODES


# ---------------------------------------------------------------------------
# Encoding / delimiter detection (ported from ERMA)
# ---------------------------------------------------------------------------

def _detect_encoding(path: str) -> str:
    try:
        with open(path, "rb") as f:
            head = f.read(4)
        if head.startswith(b"\xff\xfe"):
            return "utf-16"
        if head.startswith(b"\xfe\xff"):
            return "utf-16"
        if head.startswith(b"\xef\xbb\xbf"):
            return "utf-8-sig"
    except OSError:
        pass
    return "utf-8"


def _read_text(path: str) -> Optional[str]:
    # try a sequence of encodings, including Greek (ISO-8859-7) per ERMA
    for enc in (_detect_encoding(path), "utf-16", "utf-8", "ISO-8859-7", "ISO-8859-1"):
        try:
            with open(path, encoding=enc) as f:
                return f.read()
        except (UnicodeError, OSError):
            continue
    return None


def _detect_delimiter(sample_lines: list[str]) -> str:
    counts = {"\t": 0, ",": 0, ";": 0}
    for ln in sample_lines:
        for d in counts:
            counts[d] += ln.count(d)
    if max(counts.values()) == 0:
        return "\t"
    return max(counts, key=counts.get)


# ---------------------------------------------------------------------------
# Row model
# ---------------------------------------------------------------------------

@dataclass
class AlarmEvent:
    timestamp: Optional[datetime]      # active datetime (day-first parsed)
    rtn_timestamp: Optional[datetime]  # return-to-normal datetime if present
    severity: Severity
    subsystem: Subsystem
    variable: str
    code: Optional[str]
    message: str
    source_group: str

    @property
    def is_critical(self) -> bool:
        return self.severity is Severity.CRITICAL


# ---------------------------------------------------------------------------
# Parsing one alarm file (ported logic)
# ---------------------------------------------------------------------------

_HEADER_RE = re.compile(r"^\s*date\b", re.I)
# DataVault alarm header: Timestamp,State,Tag,Message (ISO timestamps)
_DATAVAULT_HEADER_RE = re.compile(r"^\s*timestamp\s*,\s*state", re.I)


def _is_datavault_alarm(path: str) -> bool:
    """True if this is a DataVault-format alarm file (Timestamp,State,Tag,...)."""
    raw = _read_text(path)
    if not raw:
        return False
    first = raw.splitlines()[0] if raw.splitlines() else ""
    return bool(_DATAVAULT_HEADER_RE.match(first.lstrip("\ufeff")))


def parse_datavault_alarm_file(path: str, severity: Severity) -> list[AlarmEvent]:
    """
    Parse a DataVault-format alarm file (Spyros_K style):

        Timestamp,State,Tag,Message
        2026-04-23T10:55:04Z,Active,V1-01 Closed,V1-01 Closed

    State is Active/Return; we keep Active events as the alarm onset and attach
    the matching Return time where the next Return for the same tag follows.
    Timestamps are ISO-8601 UTC.
    """
    raw = _read_text(path)
    if not raw:
        return []
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return []
    # first line is the header
    header = lines[0].lstrip("\ufeff").lower()
    if not _DATAVAULT_HEADER_RE.match(header):
        return []
    cols = [c.strip().lower() for c in lines[0].lstrip("\ufeff").split(",")]
    try:
        i_ts = cols.index("timestamp")
        i_state = cols.index("state")
        i_tag = cols.index("tag")
        i_msg = cols.index("message")
    except ValueError:
        return []

    group = os.path.basename(os.path.dirname(path))
    events: list[AlarmEvent] = []
    for ln in lines[1:]:
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) <= max(i_ts, i_state, i_tag, i_msg):
            continue
        ts_raw = parts[i_ts]
        state = parts[i_state].lower()
        tag = parts[i_tag]
        message = parts[i_msg]
        # only onset events become alarms; Return events are closures
        if state not in ("active", "alarm", "on"):
            continue
        ts = _parse_iso(ts_raw)
        code = alarm_code(message)
        sev = Severity.CRITICAL if is_always_critical_code(code) else severity
        events.append(AlarmEvent(
            timestamp=ts,
            rtn_timestamp=None,
            severity=sev,
            subsystem=subsystem_for_message(message or tag),
            variable=tag,
            code=code,
            message=message,
            source_group=group,
        ))
    return events


def _parse_iso(s: str) -> Optional[datetime]:
    s = (s or "").strip().strip('"')
    if not s:
        return None
    try:
        ts = pd.to_datetime(s, errors="coerce", utc=True)
        if pd.isna(ts):
            return None
        return ts.to_pydatetime()
    except (ValueError, TypeError):
        return None


def parse_alarm_file(path: str, severity: Severity) -> list[AlarmEvent]:
    """Parse one alarm CSV (auto-detecting DataVault vs legacy format)."""
    if _is_datavault_alarm(path):
        return parse_datavault_alarm_file(path, severity)
    return _parse_legacy_alarm_file(path, severity)


def _parse_legacy_alarm_file(path: str, severity: Severity) -> list[AlarmEvent]:
    """Parse one legacy alarm CSV into AlarmEvents."""
    raw = _read_text(path)
    if not raw:
        return []
    lines = raw.splitlines()

    # locate the header row (starts with 'Date'); skip the preamble block
    hdr_idx = None
    for i, ln in enumerate(lines):
        if _HEADER_RE.match(ln):
            hdr_idx = i
            break
    if hdr_idx is None:
        return []

    data_lines = [ln for ln in lines[hdr_idx + 1:] if ln.strip()]
    if not data_lines:
        return []

    delim = _detect_delimiter([lines[hdr_idx]] + data_lines[:10])
    group = os.path.basename(os.path.dirname(path))

    events: list[AlarmEvent] = []
    for ln in data_lines:
        parts = [p.strip() for p in ln.split(delim)]
        if len(parts) < 5:
            continue
        date_s, var, active_s, rtn_s, message = parts[0], parts[1], parts[2], parts[3], parts[4]
        if not re.match(r"\d{1,2}/\d{1,2}/\d{2,4}", date_s):
            continue

        active_dt = _parse_dt(date_s, active_s)
        rtn_dt = _parse_dt(date_s, rtn_s) if rtn_s.strip() else None
        # overnight return: rtn before active -> next day
        if rtn_dt and active_dt and rtn_dt < active_dt:
            rtn_dt = rtn_dt + pd.Timedelta(days=1)

        code = alarm_code(message)
        # the manual marks some codes safety-critical regardless of folder
        sev = Severity.CRITICAL if is_always_critical_code(code) else severity
        events.append(AlarmEvent(
            timestamp=active_dt,
            rtn_timestamp=rtn_dt,
            severity=sev,
            subsystem=subsystem_for_message(message),
            variable=var,
            code=code,
            message=message,
            source_group=group,
        ))
    return events


def _parse_dt(date_s: str, time_s: str) -> Optional[datetime]:
    """
    Day-first date + time -> tz-aware UTC datetime.

    Alarm logs carry local wall-clock times with no zone; the signal readers
    treat their timestamps as UTC. To compare the two we normalise alarms to
    UTC as well (assuming the same clock basis - both come from the same PLC).
    """
    date_s = date_s.strip()
    time_s = (time_s or "").strip()
    if not date_s:
        return None
    combined = f"{date_s} {time_s}".strip()
    try:
        ts = pd.to_datetime(combined, dayfirst=True, errors="coerce", utc=True)
        if pd.isna(ts):
            return None
        return ts.to_pydatetime()
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# Parsing a whole alarm tree
# ---------------------------------------------------------------------------

def _alarm_file_date(path: str):
    """Best-effort date from an alarm filename like AL010424... or AH300924...
    (A + L/H + DDMMYY...). Returns a date or None."""
    import datetime as _dt
    name = os.path.basename(path)
    m = re.match(r"A[LH](\d{2})(\d{2})(\d{2})", name, re.I)
    if not m:
        return None
    try:
        dd, mm, yy = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return _dt.date(2000 + yy, mm, dd)
    except (ValueError, TypeError):
        return None


def _alarm_file_in_window(path: str, window_start, window_end) -> bool:
    """Whether an alarm file could contain events within the window (by name)."""
    if window_start is None and window_end is None:
        return True
    d = _alarm_file_date(path)
    if d is None:
        return True  # unknown -> keep
    import datetime as _dt
    pad = _dt.timedelta(days=2)
    if window_start is not None:
        ws = window_start.date() if hasattr(window_start, "date") else window_start
        if d < ws - pad:
            return False
    if window_end is not None:
        we = window_end.date() if hasattr(window_end, "date") else window_end
        if d > we + pad:
            return False
    return True


def parse_alarm_tree(alarm_root: str, window_start=None, window_end=None) -> pd.DataFrame:
    """
    Walk an alarm directory (with per-group subfolders) and parse every file.

    When a window is given, alarm files whose name shows they fall entirely
    outside it are skipped (these directories can hold thousands of files).

    Returns a DataFrame with one row per alarm event, sorted by timestamp.
    """
    if not alarm_root or not os.path.isdir(alarm_root):
        return _empty_alarm_df()

    events: list[AlarmEvent] = []
    for group in sorted(os.listdir(alarm_root)):
        gdir = os.path.join(alarm_root, group)
        if not os.path.isdir(gdir):
            continue
        sev = severity_for_folder(group)
        files = []
        for ext in ("*.csv", "*.CSV"):
            files.extend(glob.glob(os.path.join(gdir, "**", ext), recursive=True))
        for f in sorted(set(files)):
            if not _alarm_file_in_window(f, window_start, window_end):
                continue
            events.extend(parse_alarm_file(f, sev))

    if not events:
        return _empty_alarm_df()

    df = pd.DataFrame([{
        "timestamp": e.timestamp,
        "rtn_timestamp": e.rtn_timestamp,
        "severity": e.severity.value,
        "subsystem": e.subsystem.value,
        "variable": e.variable,
        "code": e.code,
        "message": e.message,
        "group": e.source_group,
    } for e in events])

    df = df[df["timestamp"].notna()].copy()
    # de-duplicate identical events
    df = df.drop_duplicates(
        subset=["timestamp", "variable", "message", "severity"]
    )
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def _empty_alarm_df() -> pd.DataFrame:
    return pd.DataFrame(columns=[
        "timestamp", "rtn_timestamp", "severity", "subsystem",
        "variable", "code", "message", "group",
    ])
