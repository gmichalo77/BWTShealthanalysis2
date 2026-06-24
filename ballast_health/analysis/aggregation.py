"""
Finding aggregation.

The point-level within-operation detectors (spike, step_change) can emit many
findings for one signal in one operation. Per the agreed design (option 3), we
collapse those into a single per-(signal, operation, detector) summary finding
that reports the count and the worst severity, while keeping the individual
findings underneath for drill-down.

Whole-operation shape detectors (flatline, oscillation) already emit at most one
finding per (signal, operation), so they pass through but are represented in the
same aggregated structure for a uniform UI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Sequence

from .within_operation import WithinOpFinding

# Detectors that are inherently point-level (many per op) vs whole-op (one per op)
POINT_LEVEL_DETECTORS = {"spike", "step_change"}
WHOLE_OP_DETECTORS = {"flatline", "oscillation"}


@dataclass
class AggregatedFinding:
    """A per-(signal, operation, detector) summary with drill-down detail."""
    detector: str
    tag: str
    operation_index: int
    count: int
    max_severity: float
    mean_severity: float
    first_ts: Optional[datetime]
    last_ts: Optional[datetime]
    description: str
    members: list = field(default_factory=list)  # original WithinOpFinding list

    @property
    def is_point_level(self) -> bool:
        return self.detector in POINT_LEVEL_DETECTORS


def aggregate_within_findings(
    findings: Sequence[WithinOpFinding],
) -> list[AggregatedFinding]:
    """
    Group within-operation findings by (tag, operation, detector) and summarise.

    Point-level detectors are collapsed with a count; whole-op detectors keep
    their single finding but adopt the same structure.
    """
    groups: dict[tuple, list[WithinOpFinding]] = {}
    for f in findings:
        groups.setdefault((f.tag, f.operation_index, f.detector), []).append(f)

    out: list[AggregatedFinding] = []
    for (tag, op_idx, detector), members in groups.items():
        severities = [m.severity for m in members]
        max_sev = max(severities)
        mean_sev = sum(severities) / len(severities)
        starts = [m.start for m in members if m.start is not None]
        ends = [m.end for m in members if m.end is not None]
        first_ts = min(starts) if starts else None
        last_ts = max(ends) if ends else None

        if detector in POINT_LEVEL_DETECTORS and len(members) > 1:
            desc = (f"{tag}: {len(members)} {detector.replace('_', ' ')} events "
                    f"in operation {op_idx} (worst severity {max_sev:.2f})")
        else:
            # single event (point-level singleton or whole-op detector)
            desc = members[0].description

        out.append(AggregatedFinding(
            detector=detector, tag=tag, operation_index=op_idx,
            count=len(members), max_severity=max_sev, mean_severity=mean_sev,
            first_ts=first_ts, last_ts=last_ts, description=desc,
            members=list(members),
        ))

    out.sort(key=lambda a: a.max_severity, reverse=True)
    return out
