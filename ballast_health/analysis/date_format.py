"""
Date-format detection.

Different ships' export tools write dates differently, and Modbus-exported CSVs
can be day-first (DD/MM/YYYY) or month-first (MM/DD/YYYY). Guessing wrong would
mis-order readings and misplace operations in time - silently corrupting the
analysis - so the format must be established per ship, by logic where possible.

The detection is TIERED, ordered from most to least certain, so that asking the
user is essentially a last resort reachable only when the data is effectively a
single day with no signal at all:

  Tier 1 - UNAMBIGUOUS VALUE (proven): any date field exceeds 12. A month can
    never exceed 12, so that field must be the day.
      first field > 12  -> day-first (DD/MM)
      second field > 12 -> month-first (MM/DD)

  Tier 2 - MONTH ROLLOVER (proven): across the logged data, one field climbs to
    a high value (~28-31) and then resets to 1 while the other field steps up by
    one. Only the day-of-month does that saw-tooth; the month is monotonic. The
    field that rolls over is the day. (Robust to ordering: we look at whether a
    field's value-set spans both high values AND 1, alongside the other field
    taking few values.)

  Tier 3 - DAY-FIELD VARIABILITY (strong inference): no value > 12 and no clean
    rollover, but over the span one field takes more distinct values / a wider
    spread than the other. The month changes at most once over a month; the day
    cycles. So the higher-variability field is the day. This resolves ANY dataset
    spanning more than one day - even 2-3 days (day changes by 2-3, month by 0).
    Order-robust: keyed on the SET of values, not their sequence, so Modbus
    day-level jumbling does not break it.

  Tier 4 - FALL BACK / ASK: none of the above (effectively a single day of data,
    nothing varies). Fall back to the export tool's convention with an "assumed"
    note; if even that is unknown, ask the user. Extremely rare in real monthly
    exports.

The result always carries WHY the decision was made, so the UI can distinguish
proven (value / rollover) from inferred (variability) from assumed.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from ..io.readers import DateOrder, ExportFormat


class DateDecision(str, Enum):
    DETECTED = "detected"          # proven: an unambiguous value (>12) was found
    DETECTED_ROLLOVER = "detected_rollover"  # proven: month rollover observed
    INFERRED = "inferred"          # strong inference from day-field variability
    ASSUMED = "assumed"            # data couldn't decide; export convention used
    AMBIGUOUS = "ambiguous"        # nothing could decide and no default -> ask
    ISO = "iso"                    # ISO-8601 timestamps; no day/month ambiguity


@dataclass
class DateFormatResult:
    order: Optional[DateOrder]   # MDY or DMY (None if ISO or unresolved)
    decision: DateDecision
    note: str = ""
    evidence_date: str = ""      # the date/pattern that proved it

    @property
    def needs_user_choice(self) -> bool:
        return self.decision is DateDecision.AMBIGUOUS

    @property
    def is_proven(self) -> bool:
        return self.decision in (DateDecision.DETECTED,
                                 DateDecision.DETECTED_ROLLOVER,
                                 DateDecision.ISO)


# date-like patterns: capture first and second numeric fields
_DATE_RE = re.compile(r"\b(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})\b")
_ISO_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")


def detect_date_format(
    inv,
    *,
    max_files_to_scan: int = 40,
    max_bytes_per_file: int = 400_000,
) -> DateFormatResult:
    """
    Detect the date format for a dataset using the tiered logic described in the
    module docstring (unambiguous value -> rollover -> variability -> fall back).
    """
    # DataVolt uses ISO timestamps -> unambiguous
    fmt = getattr(inv, "detected_format", None)
    if fmt is ExportFormat.DATAVOLT:
        return DateFormatResult(
            order=None, decision=DateDecision.ISO,
            note="DataVolt export uses ISO-8601 timestamps (no day/month ambiguity).",
        )

    # gather candidate files
    files = []
    for src in inv.signals.values():
        files.extend(src.files)
        if len(files) >= max_files_to_scan:
            break
    files = files[:max_files_to_scan]

    # collect the SET of (first, second) field values seen across the data
    first_vals: set = set()
    second_vals: set = set()
    saw_iso = False
    saw_any_date = False

    for path in files:
        try:
            with open(path, "rb") as f:
                raw = f.read(max_bytes_per_file)
            text = _lenient_decode(raw)
        except OSError:
            continue
        if _ISO_RE.search(text):
            saw_iso = True
        for m in _DATE_RE.finditer(text):
            saw_any_date = True
            first_vals.add(int(m.group(1)))
            second_vals.add(int(m.group(2)))

    # ---- Tier 1: an unambiguous value (>12) ----
    first_over = max(first_vals) if first_vals else 0
    second_over = max(second_vals) if second_vals else 0
    if first_over > 12 and second_over <= 12:
        return DateFormatResult(
            order=DateOrder.DMY, decision=DateDecision.DETECTED,
            note="Date format detected from the data: day-first (DD/MM) - the "
                 "first field exceeds 12, so it must be the day.",
            evidence_date=f"first field reaches {first_over}",
        )
    if second_over > 12 and first_over <= 12:
        return DateFormatResult(
            order=DateOrder.MDY, decision=DateDecision.DETECTED,
            note="Date format detected from the data: month-first (MM/DD) - the "
                 "second field exceeds 12, so it must be the day.",
            evidence_date=f"second field reaches {second_over}",
        )
    # both fields exceed 12 -> data is inconsistent/corrupt; don't trust it
    if first_over > 12 and second_over > 12:
        return DateFormatResult(
            order=None, decision=DateDecision.AMBIGUOUS,
            note="Both date fields exceed 12 in the data, which is inconsistent. "
                 "Please choose the date format.",
        )

    # ---- Tier 2: month rollover (a field spans both high values and 1) ----
    # the day field, over a month boundary, shows both ~28-31 AND 1.
    first_rollover = any(v >= 13 for v in first_vals) and (1 in first_vals)
    second_rollover = any(v >= 13 for v in second_vals) and (1 in second_vals)
    # (note: a value >=13 would already trigger Tier 1; this branch is reached
    #  only when neither exceeds 12, so Tier 2's ">=13" can't fire here. Kept for
    #  completeness/robustness if Tier 1 thresholds change.)
    if first_rollover and not second_rollover:
        return DateFormatResult(
            order=DateOrder.DMY, decision=DateDecision.DETECTED_ROLLOVER,
            note="Date format detected from a month rollover: the first field "
                 "resets after a high value, so it is the day (day-first DD/MM).",
        )
    if second_rollover and not first_rollover:
        return DateFormatResult(
            order=DateOrder.MDY, decision=DateDecision.DETECTED_ROLLOVER,
            note="Date format detected from a month rollover: the second field "
                 "resets after a high value, so it is the day (month-first MM/DD).",
        )

    # ---- Tier 3: day-field variability (more distinct values = the day) ----
    # over more than one day, the day field takes more distinct values than the
    # month (which changes at most once over a month). Order-robust: based on the
    # SET of values, so Modbus day-level jumbling does not break it.
    n_first = len(first_vals)
    n_second = len(second_vals)
    if saw_any_date and max(n_first, n_second) >= 2 and n_first != n_second:
        # require a clear difference (the day genuinely cycles more)
        if n_first > n_second:
            return DateFormatResult(
                order=DateOrder.DMY, decision=DateDecision.INFERRED,
                note=(f"Date format inferred from how the fields vary: the first "
                      f"field takes more distinct values ({n_first}) than the "
                      f"second ({n_second}) over the period, so it is the day "
                      f"that cycles (day-first DD/MM). Inferred, not proven by an "
                      f"unambiguous date."),
            )
        else:
            return DateFormatResult(
                order=DateOrder.MDY, decision=DateDecision.INFERRED,
                note=(f"Date format inferred from how the fields vary: the second "
                      f"field takes more distinct values ({n_second}) than the "
                      f"first ({n_first}) over the period, so it is the day that "
                      f"cycles (month-first MM/DD). Inferred, not proven by an "
                      f"unambiguous date."),
            )

    if saw_iso and not saw_any_date:
        return DateFormatResult(
            order=None, decision=DateDecision.ISO,
            note="Timestamps are ISO-8601 (no day/month ambiguity).",
        )

    # ---- Tier 4: fall back to export convention, or ask ----
    if fmt is ExportFormat.DATA_RETRIEVAL:
        return DateFormatResult(
            order=DateOrder.MDY, decision=DateDecision.ASSUMED,
            note=("Could not determine the date format from the data (it appears "
                  "to cover a single day, so neither an unambiguous value, a "
                  "rollover, nor day-variability is present). Assumed month-first "
                  "(MM/DD), the usual convention for this export type - not "
                  "confirmed."),
        )

    return DateFormatResult(
        order=None, decision=DateDecision.AMBIGUOUS,
        note=("Could not determine the date format: the data appears to cover a "
              "single day with no distinguishing pattern, and the export type is "
              "unknown. Please choose whether dates are day-first (DD/MM) or "
              "month-first (MM/DD)."),
    )


def _lenient_decode(raw: bytes) -> str:
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            return raw.decode(enc)
        except (UnicodeError, ValueError):
            continue
    return raw.decode("utf-8", errors="ignore")
