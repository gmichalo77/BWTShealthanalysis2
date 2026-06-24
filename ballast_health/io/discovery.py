"""
Dataset discovery: turn a folder on disk into a structured inventory of a ship's
ballast-system export, independent of which folder layout the export used.

Three layouts have been observed across the four sample datasets:

  Spyros_K          ->  <root>/CPA/CPA_Logs/<TAG>/*.csv
                        <root>/CPA/CPA_Alarms/<GROUP>/*.csv
  CPA_1             ->  <root>/CPA/Log/<TAG>/*.CSV
                        <root>/CPA/Alarm/<GROUP>/*.CSV
  AKTEA_II          ->  <root>/Log/<TAG>/*.csv            (no Alarm folder seen)
  Captain_Lefteris  ->  <root>/Log/<TAG>/*.csv

So "logs" live under a folder whose name starts with ``Log`` (``Log`` or
``CPA_Logs``) and "alarms" under one whose name starts with ``Alarm`` (``Alarm``
or ``CPA_Alarms``). We locate those by walking, rather than hard-coding paths.

A handful of "tags" are not numeric time-series but metadata or auth artefacts
(``AUTHORIZATION01.USERNAME``, ``AUTHORIZATION01.USERPW``, ``FS_NAME``,
``CELL_TYPE``). These are classified separately so they don't pollute signal
analysis.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Optional

from .readers import ExportFormat, detect_encoding, detect_format

# Folder-name prefixes (case-insensitive) that hold per-tag time-series.
_LOG_DIR_PREFIXES = ("log", "cpa_logs")
# Folder-name prefixes that hold alarm/event logs.
_ALARM_DIR_PREFIXES = ("alarm", "cpa_alarms")

# Tag names that are metadata / non-signal, matched case-insensitively.
_NON_SIGNAL_TAGS = {
    "fs_name", "cell_type",
}
_AUTH_PATTERN = re.compile(r"AUTHORIZATION", re.IGNORECASE)

_CSV_EXT = (".csv",)


@dataclass
class SignalSource:
    """One signal tag and the file(s) that hold its data."""
    tag: str
    files: list[str]
    kind: str = "signal"               # "signal" | "metadata" | "auth"
    total_bytes: int = 0

    @property
    def file_count(self) -> int:
        return len(self.files)


@dataclass
class AlarmSource:
    """One alarm/event group and its file(s)."""
    group: str
    files: list[str]
    total_bytes: int = 0


@dataclass
class DatasetInventory:
    """Everything we know about one ship's export folder."""
    name: str
    root: str
    log_dir: Optional[str]
    alarm_dir: Optional[str]
    signals: dict[str, SignalSource] = field(default_factory=dict)
    metadata: dict[str, SignalSource] = field(default_factory=dict)
    auth: dict[str, SignalSource] = field(default_factory=dict)
    alarms: dict[str, AlarmSource] = field(default_factory=dict)
    detected_format: ExportFormat = ExportFormat.UNKNOWN
    detected_encoding: str = ""

    @property
    def signal_count(self) -> int:
        return len(self.signals)

    @property
    def total_signal_bytes(self) -> int:
        return sum(s.total_bytes for s in self.signals.values())

    def summary(self) -> str:
        return (
            f"{self.name}: {self.signal_count} signals, "
            f"{len(self.alarms)} alarm groups, "
            f"format={self.detected_format.value}, "
            f"{self.total_signal_bytes/1e6:.1f} MB of signal data"
        )


def _classify_tag(tag: str) -> str:
    if _AUTH_PATTERN.search(tag):
        return "auth"
    if tag.lower() in _NON_SIGNAL_TAGS:
        return "metadata"
    return "signal"


def _list_data_files(folder: str) -> list[str]:
    out = []
    for entry in sorted(os.listdir(folder)):
        full = os.path.join(folder, entry)
        if os.path.isfile(full) and entry.lower().endswith(_CSV_EXT):
            out.append(full)
    return out


def _find_special_dirs(root: str) -> tuple[Optional[str], Optional[str]]:
    """Walk to find the log dir and alarm dir by folder-name prefix."""
    log_dir = None
    alarm_dir = None
    for cur, dirs, _files in os.walk(root):
        base = os.path.basename(cur).lower()
        if log_dir is None and base.startswith(_LOG_DIR_PREFIXES):
            log_dir = cur
        if alarm_dir is None and base.startswith(_ALARM_DIR_PREFIXES):
            alarm_dir = cur
        if log_dir and alarm_dir:
            break
    return log_dir, alarm_dir


def build_inventory(root: str, name: Optional[str] = None) -> DatasetInventory:
    """
    Inspect an extracted dataset folder and return a :class:`DatasetInventory`.

    Format/encoding are sampled from the first signal file found.
    """
    name = name or os.path.basename(os.path.normpath(root))
    log_dir, alarm_dir = _find_special_dirs(root)

    inv = DatasetInventory(
        name=name, root=root, log_dir=log_dir, alarm_dir=alarm_dir
    )

    # ---- signals ----
    if log_dir and os.path.isdir(log_dir):
        for tag in sorted(os.listdir(log_dir)):
            tag_dir = os.path.join(log_dir, tag)
            if not os.path.isdir(tag_dir):
                continue
            files = _list_data_files(tag_dir)
            if not files:
                continue
            total = sum(os.path.getsize(f) for f in files)
            kind = _classify_tag(tag)
            src = SignalSource(tag=tag, files=files, kind=kind, total_bytes=total)
            if kind == "signal":
                inv.signals[tag] = src
            elif kind == "metadata":
                inv.metadata[tag] = src
            else:
                inv.auth[tag] = src

    # ---- alarms ----
    if alarm_dir and os.path.isdir(alarm_dir):
        for group in sorted(os.listdir(alarm_dir)):
            grp_dir = os.path.join(alarm_dir, group)
            if not os.path.isdir(grp_dir):
                continue
            files = _list_data_files(grp_dir)
            if not files:
                continue
            total = sum(os.path.getsize(f) for f in files)
            inv.alarms[group] = AlarmSource(
                group=group, files=files, total_bytes=total
            )

    # ---- format / encoding sample ----
    sample_file = None
    if inv.signals:
        # pick the first signal with the smallest file to sample quickly
        first_tag = next(iter(inv.signals.values()))
        if first_tag.files:
            sample_file = min(first_tag.files, key=os.path.getsize)
    if sample_file:
        inv.detected_encoding = detect_encoding(sample_file)
        inv.detected_format = detect_format(sample_file, inv.detected_encoding)

    return inv


def discover_datasets(parent: str) -> list[DatasetInventory]:
    """
    Given a parent folder containing several extracted datasets (one sub-folder
    per ship), return an inventory for each.
    """
    out = []
    for entry in sorted(os.listdir(parent)):
        full = os.path.join(parent, entry)
        if os.path.isdir(full):
            inv = build_inventory(full, name=entry)
            if inv.signal_count or inv.alarms:
                out.append(inv)
    return out
