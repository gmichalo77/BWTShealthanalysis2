"""
Core readers for the two ballast-system export formats.

Two formats exist in the wild, both representing the same underlying signals:

1. DataVolt  (e.g. the "Spyros_K" export)
   - UTF-8 encoded
   - Has a header row: ``Timestamp,Value,Quality``
   - Timestamp is ISO-8601 UTC, e.g. ``2026-04-08T08:30:13Z``
   - Quality is a WORD, e.g. ``Good``
   - Files are organised monthly:  ``CPA_<TAG>_2026-04.csv``

2. Data retrieval  (e.g. "CPA_1", "AKTEA_II", "Captain_Lefteris")
   - UTF-16 (LE, with BOM) encoded
   - NO header row
   - Timestamp is ``MM/DD/YY HH:MM:SS``, e.g. ``06/27/24 19:41:25``
   - Quality is a NUMBER, e.g. 0 / 1 / 2  (meaning TBC with vendor)
   - Files are organised daily:  ``D<YYMMDD>0.csv``  (the trailing digit
     appears to be a part/segment index)

Both formats share the same logical schema:  (timestamp, value, quality).
Some signals carry TEXT values rather than numbers (e.g. CELL_TYPE="Electrolyt",
FS_NAME="Honsberg"), so values are not assumed to be numeric at read time.

Design notes
------------
* The largest single signal file observed is ~2.2 million rows (132 MB).
  Readers therefore stream row-by-row and never hold an entire raw file in
  memory unless explicitly asked for a DataFrame.
* Encoding and format are DETECTED from the file's bytes, not assumed from the
  folder name, so a mislabelled or mixed dataset still parses correctly.
* The ``mixed`` date-order ambiguity (DD/MM vs MM/DD) in some data-retrieval
  exports is handled by a configurable ``DateOrder`` policy. The default is the
  observed MM/DD/YY, but this can be switched per-dataset once the supervisor
  confirms which files differ.
"""

from __future__ import annotations

import csv
import io
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Iterator, Optional, Union

# ---------------------------------------------------------------------------
# Format / encoding detection
# ---------------------------------------------------------------------------

class ExportFormat(str, Enum):
    DATAVOLT = "datavolt"            # UTF-8, header, ISO timestamps, word quality
    DATA_RETRIEVAL = "data_retrieval"  # UTF-16, no header, MM/DD/YY, numeric quality
    UNKNOWN = "unknown"


class DateOrder(str, Enum):
    """Interpretation of the ambiguous numeric date in data-retrieval files."""
    MDY = "MDY"   # MM/DD/YY  (observed default)
    DMY = "DMY"   # DD/MM/YY  (some 'mixed' files may use this - TBC)


# Byte signatures
_UTF16_LE_BOM = b"\xff\xfe"
_UTF16_BE_BOM = b"\xfe\xff"
_UTF8_BOM = b"\xef\xbb\xbf"


def detect_encoding(path: str) -> str:
    """Return a Python codec name based on the file's BOM / byte pattern."""
    with open(path, "rb") as fh:
        head = fh.read(4)
    if head.startswith(_UTF16_LE_BOM):
        return "utf-16"
    if head.startswith(_UTF16_BE_BOM):
        return "utf-16"
    if head.startswith(_UTF8_BOM):
        return "utf-8-sig"
    # Heuristic: UTF-16LE text without BOM has 0x00 as every 2nd byte
    if len(head) >= 4 and head[1] == 0 and head[3] == 0:
        return "utf-16-le"
    return "utf-8"


def _is_header_line(line: str) -> bool:
    """A header row starts with the literal word 'timestamp' (any value-column
    name: 'Value' in DataVolt, 'Data' in some UTF-16 exports)."""
    return line.strip().lstrip("\ufeff").lower().startswith("timestamp")


def detect_format(path: str, encoding: Optional[str] = None) -> ExportFormat:
    """
    Decide the export format from the file's content.

    Three header conventions have been observed, so detection is driven by the
    TIMESTAMP STYLE of the first data row rather than a specific column name:

      * DataVolt        -> ISO-8601 timestamps (``2026-04-08T08:30:13Z``)
                           Always UTF-8, always has a ``Timestamp,Value,Quality``
                           header.
      * Data retrieval  -> slash timestamps (``06/27/24 19:41:25``)
                           UTF-16; may or may not carry a header. The header,
                           when present, uses the column name ``Data``.

    The header (if any) is skipped before inspecting the first data row.
    """
    enc = encoding or detect_encoding(path)
    try:
        with open(path, encoding=enc, errors="replace") as fh:
            first = fh.readline()
            if _is_header_line(first):
                data_line = fh.readline()
            else:
                data_line = first
    except (OSError, UnicodeError):
        return ExportFormat.UNKNOWN

    data_line = (data_line or "").strip().lstrip("\ufeff")
    if not data_line:
        return ExportFormat.UNKNOWN

    first_field = data_line.split(",", 1)[0].strip().strip('"')

    if _looks_like_slash_datetime(first_field):
        return ExportFormat.DATA_RETRIEVAL
    if _looks_like_iso_datetime(first_field):
        return ExportFormat.DATAVOLT

    return ExportFormat.UNKNOWN


def _looks_like_iso_datetime(s: str) -> bool:
    s = s.strip().strip('"')
    # e.g. 2026-04-08T08:30:13Z  or  2026-04-08 08:30:13
    if len(s) < 10 or s[4] != "-" or s[7] != "-":
        return False
    return s[:4].isdigit() and s[5:7].isdigit() and s[8:10].isdigit()


def _looks_like_slash_datetime(s: str) -> bool:
    parts = s.split()
    if len(parts) != 2:
        return False
    date_part, time_part = parts
    if date_part.count("/") != 2 or time_part.count(":") != 2:
        return False
    d = date_part.split("/")
    return len(d) == 3 and all(x.isdigit() for x in d)


# ---------------------------------------------------------------------------
# The unified record
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class Reading:
    """One logical data point, normalised across both formats."""
    timestamp: Optional[datetime]      # tz-aware UTC where known; None if unparseable
    value_raw: str                     # original string value, always preserved
    value: Optional[float]             # float if numeric, else None
    text_value: Optional[str]          # set when the value is non-numeric text
    quality_raw: str                   # original quality token ("Good", "1", ...)
    quality_norm: Optional[bool]       # normalised good/bad if known, else None
    line_no: int = 0                   # source line, for diagnostics

    @property
    def is_numeric(self) -> bool:
        return self.value is not None


# ---------------------------------------------------------------------------
# Quality normalisation
#   IMPORTANT: the numeric quality codes (0/1/2) are NOT yet confirmed with the
#   vendor. We map the WORD form ("Good") confidently, but for numeric codes we
#   record quality_norm=None so that downstream code never silently trusts an
#   unverified assumption. A single switch flips this once confirmed.
# ---------------------------------------------------------------------------

# Toggle: set to a dict like {"1": True, "0": False, "2": False} once confirmed.
NUMERIC_QUALITY_MAP: dict[str, bool] = {}

_WORD_QUALITY_GOOD = {"good", "ok", "valid"}
_WORD_QUALITY_BAD = {"bad", "uncertain", "stale", "comm", "comm_fail", "invalid"}


def normalise_quality(token: str) -> Optional[bool]:
    t = token.strip().strip('"').lower()
    if t in _WORD_QUALITY_GOOD:
        return True
    if t in _WORD_QUALITY_BAD:
        return False
    if t in NUMERIC_QUALITY_MAP:           # only if explicitly configured
        return NUMERIC_QUALITY_MAP[t]
    return None                            # unknown / not yet confirmed


# ---------------------------------------------------------------------------
# Timestamp parsing
# ---------------------------------------------------------------------------

def parse_iso_timestamp(s: str) -> Optional[datetime]:
    s = s.strip().strip('"')
    if not s:
        return None
    try:
        # Handles trailing 'Z'
        if s.endswith("Z"):
            return datetime.fromisoformat(s[:-1]).replace(tzinfo=timezone.utc)
        dt = datetime.fromisoformat(s)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def parse_slash_timestamp(s: str, order: DateOrder = DateOrder.MDY) -> Optional[datetime]:
    """
    Parse ``MM/DD/YY HH:MM:SS`` (or DD/MM/YY under DMY policy).

    Two-digit years are mapped to 2000-2099 (these are modern shipboard systems).
    Returns a tz-aware UTC datetime, or None if unparseable.
    """
    s = s.strip().strip('"')
    parts = s.split()
    if len(parts) != 2:
        return None
    date_part, time_part = parts
    dp = date_part.split("/")
    tp = time_part.split(":")
    if len(dp) != 3 or len(tp) != 3:
        return None
    try:
        a, b, yy = (int(x) for x in dp)
        hh, mm, ss = (int(x) for x in tp)
    except ValueError:
        return None

    if order is DateOrder.MDY:
        month, day = a, b
    else:
        day, month = a, b

    year = 2000 + yy if yy < 100 else yy

    # Validate; if invalid under the chosen order, signal failure (caller may
    # retry with the other order during the 'mixed' reconciliation step).
    try:
        return datetime(year, month, day, hh, mm, ss, tzinfo=timezone.utc)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Value parsing
# ---------------------------------------------------------------------------

def parse_value(token: str) -> tuple[Optional[float], Optional[str]]:
    """
    Return (numeric_value, text_value). Exactly one is non-None for a populated
    field. Empty strings yield (None, None).
    """
    raw = token.strip().strip('"')
    if raw == "":
        return None, None
    try:
        return float(raw), None
    except ValueError:
        return None, raw


# ---------------------------------------------------------------------------
# The reader
# ---------------------------------------------------------------------------

@dataclass
class ReadStats:
    rows_total: int = 0
    rows_parsed: int = 0
    rows_bad_timestamp: int = 0
    rows_bad_value: int = 0
    rows_text_value: int = 0
    quality_counts: dict[str, int] = field(default_factory=dict)


def iter_readings(
    path: str,
    *,
    fmt: Optional[ExportFormat] = None,
    encoding: Optional[str] = None,
    date_order: DateOrder = DateOrder.MDY,
    stats: Optional[ReadStats] = None,
) -> Iterator[Reading]:
    """
    Stream :class:`Reading` objects from a single signal CSV of either format.

    The file is auto-detected unless ``fmt``/``encoding`` are supplied. This is a
    generator: memory use stays flat even on multi-million-row files.
    """
    enc = encoding or detect_encoding(path)
    fmt = fmt or detect_format(path, enc)

    with open(path, encoding=enc, errors="replace", newline="") as fh:
        # Skip a header line if present. A header exists in DataVolt always, and
        # in some UTF-16 data-retrieval exports (Captain_Lefteris uses
        # 'Timestamp,Data,Quality'); plain CPA_1/AKTEA_II have none. Detecting it
        # directly handles all three rather than assuming by format.
        pos = fh.tell()
        first_line = fh.readline()
        if not _is_header_line(first_line):
            fh.seek(pos)  # no header: rewind so the first data row isn't lost

        reader = csv.reader(fh)

        for line_no, row in enumerate(reader, start=1):
            if not row:
                continue
            if stats:
                stats.rows_total += 1

            # Expect at least 3 fields; tolerate extra trailing commas
            if len(row) < 3:
                # Some text values may legitimately contain commas inside quotes;
                # csv.reader already handles quoting, so a <3 row is malformed.
                if stats:
                    stats.rows_bad_value += 1
                continue

            ts_raw, val_raw, qual_raw = row[0], row[1], row[2]

            if fmt is ExportFormat.DATAVOLT:
                ts = parse_iso_timestamp(ts_raw)
            else:
                ts = parse_slash_timestamp(ts_raw, order=date_order)

            value, text_value = parse_value(val_raw)
            qnorm = normalise_quality(qual_raw)

            if stats:
                if ts is None:
                    stats.rows_bad_timestamp += 1
                if text_value is not None:
                    stats.rows_text_value += 1
                if value is None and text_value is None:
                    stats.rows_bad_value += 1
                if value is not None or text_value is not None:
                    stats.rows_parsed += 1
                qkey = qual_raw.strip().strip('"')
                stats.quality_counts[qkey] = stats.quality_counts.get(qkey, 0) + 1

            yield Reading(
                timestamp=ts,
                value_raw=val_raw.strip().strip('"'),
                value=value,
                text_value=text_value,
                quality_raw=qual_raw.strip().strip('"'),
                quality_norm=qnorm,
                line_no=line_no,
            )


def read_signal_dataframe(
    path: str,
    *,
    date_order: DateOrder = DateOrder.MDY,
    numeric_only: bool = False,
):
    """
    Convenience loader returning a pandas DataFrame for a single signal file.

    Columns: timestamp (UTC), value, text_value, quality_raw, quality_norm.
    For very large files prefer :func:`iter_readings`; this materialises rows.
    """
    import pandas as pd

    stats = ReadStats()
    records = []
    for r in iter_readings(path, date_order=date_order, stats=stats):
        if numeric_only and r.value is None:
            continue
        records.append(
            (r.timestamp, r.value, r.text_value, r.quality_raw, r.quality_norm)
        )

    df = pd.DataFrame.from_records(
        records,
        columns=["timestamp", "value", "text_value", "quality_raw", "quality_norm"],
    )
    if not df.empty:
        df = df.sort_values("timestamp").reset_index(drop=True)
    df.attrs["read_stats"] = stats
    df.attrs["source_path"] = path
    return df
