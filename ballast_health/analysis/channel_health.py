"""
Channel health assessment.

The exhaustive data scan revealed that roughly half of every ship's signal
channels are structurally inert, and that which physical channel carries the
live data is NOT consistent across ships (Spyros_K's live channel is the
``_A``-suffixed one; the data-retrieval ships use the base name). This module
classifies every channel so the analysis only ever runs on real, live data.

Channel classes
---------------
  DEAD_CONSTANT   : numeric but never changes (e.g. permanently 0.0) - an
                    unpopulated PLC slot (TR3, B-side, APT unit, unused TRO).
  DEAD_SIGNAL_LOSS: numeric but permanently sitting at/under the 4-20 mA
                    signal-loss floor (e.g. PIT permanently -3.5) - a
                    disconnected channel, NOT an intermittent fault.
  ALL_NAN         : no parseable numeric values at all (e.g. LSA_2_NAT).
  TEXT            : categorical/metadata (CELL_TYPE, FS_NAME).
  LIVE            : carries genuinely varying numeric data - analyse this.

Live-channel selection
----------------------
For a logical signal that appears as sibling channels (e.g. ``PIT_1`` and
``PIT_1_A``), the live one is chosen EMPIRICALLY - whichever sibling actually
carries varying, in-range data - rather than by naming convention, because the
convention is inverted between ship types.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np

from .signal_reference import spec_for_tag, looks_like_signal_loss


class ChannelClass(str, Enum):
    LIVE = "live"
    DEAD_CONSTANT = "dead_constant"
    DEAD_SIGNAL_LOSS = "dead_signal_loss"
    ALL_NAN = "all_nan"
    TEXT = "text"
    EMPTY = "empty"


@dataclass
class ChannelHealth:
    tag: str
    cls: ChannelClass
    n_numeric: int = 0
    n_text: int = 0
    n_nan: int = 0
    vmin: Optional[float] = None
    vmax: Optional[float] = None
    constant_value: Optional[float] = None
    signal_loss_fraction: float = 0.0   # fraction of rows at the loss floor
    note: str = ""

    @property
    def is_analysable(self) -> bool:
        return self.cls is ChannelClass.LIVE


@dataclass
class ChannelHealthConfig:
    # a channel is "dead constant" if its value range is below this (absolute)
    constant_eps: float = 1e-9
    # a channel is "dead signal loss" if at least this fraction of its rows are
    # at/under the signal-loss floor (i.e. essentially always disconnected)
    dead_loss_fraction: float = 0.95
    # need at least this many numeric rows to judge a channel live vs dead
    min_numeric_rows: int = 5


def assess_channel(
    tag: str,
    values: np.ndarray,
    n_text: int = 0,
    n_nan: int = 0,
    cfg: Optional[ChannelHealthConfig] = None,
) -> ChannelHealth:
    """
    Classify one channel from its numeric values (NaNs already removed) plus
    counts of text/NaN rows seen.
    """
    cfg = cfg or ChannelHealthConfig()
    v = values[np.isfinite(values)] if values is not None else np.array([])
    n = v.size

    h = ChannelHealth(tag=tag, cls=ChannelClass.LIVE, n_numeric=n,
                      n_text=n_text, n_nan=n_nan)

    # text/metadata channel
    if n == 0 and n_text > 0:
        h.cls = ChannelClass.TEXT
        h.note = "categorical/metadata channel"
        return h

    # all-NaN / empty
    if n == 0:
        h.cls = ChannelClass.ALL_NAN if n_nan > 0 else ChannelClass.EMPTY
        h.note = "no parseable numeric values"
        return h

    h.vmin = float(np.min(v))
    h.vmax = float(np.max(v))

    if n < cfg.min_numeric_rows:
        h.cls = ChannelClass.LIVE  # too few to call dead; let downstream guard
        h.note = "very few samples"
        return h

    # dead constant
    if (h.vmax - h.vmin) <= cfg.constant_eps:
        h.cls = ChannelClass.DEAD_CONSTANT
        h.constant_value = h.vmin
        h.note = f"constant at {h.vmin:g} (unpopulated channel)"
        return h

    spec = spec_for_tag(tag)

    # dead signal-loss: (almost) always at/under the 4-20mA signal-loss floor.
    # The floor (e.g. ~-3.5 bar for pressure, ~-25 for H2/temp/conductivity) is
    # the value a sensor reports when its wire is cut (0 mA). A channel sitting
    # there permanently is disconnected. NOTE: mild negative pressure (e.g. -0.2
    # bar) is a VALID vacuum/suction reading per the manual and the supervisor,
    # so we key on the loss FLOOR specifically, not on "is negative".
    loss_mask = np.array([looks_like_signal_loss(tag, x) for x in v])
    h.signal_loss_fraction = float(np.mean(loss_mask))
    if h.signal_loss_fraction >= cfg.dead_loss_fraction:
        h.cls = ChannelClass.DEAD_SIGNAL_LOSS
        h.note = (f"{h.signal_loss_fraction*100:.0f}% of rows at signal-loss "
                  f"floor (disconnected channel)")
        return h

    # dead "confined below the physical operating band": a channel whose entire
    # observed range sits at or below the bottom of its physical range, where
    # that bottom is itself non-physical for a working sensor. This catches the
    # dead base channels that toggle between the loss floor and 0 (e.g. PIT_1 in
    # [-3.5, 0], H2/SMD/T1 in [-25, 0]) WITHOUT killing a pressure sensor that
    # legitimately operates in mild vacuum.
    #
    # Rule: if the channel never rises above the signal-loss floor region into
    # real positive operation AND its max is <= 0, it is dead. For pressure we
    # additionally require the max to be <= 0 (never positive) because a working
    # pressure sensor on a running ballast system reaches positive pressure; mild
    # negative excursions on an OTHERWISE-positive channel keep it live.
    if spec.signal_loss_below is not None:
        floor = spec.signal_loss_below
        # channel confined entirely to the dead band [floor_ish, 0]
        if h.vmax <= 0.0 and h.vmin <= floor:
            h.cls = ChannelClass.DEAD_SIGNAL_LOSS
            h.note = (f"channel confined to [{h.vmin:g}, {h.vmax:g}] - toggles "
                      f"at/near the signal-loss floor ({floor:g}) and never "
                      f"reaches positive operation; disconnected/unpopulated")
            return h

    # otherwise live (may still have INTERMITTENT signal loss - that's a real
    # finding handled elsewhere, not a dead channel)
    h.cls = ChannelClass.LIVE
    if h.signal_loss_fraction > 0:
        h.note = (f"live; {h.signal_loss_fraction*100:.1f}% intermittent "
                  f"signal-loss events")
    return h


# ---------------------------------------------------------------------------
# Live-channel selection among sibling channels
# ---------------------------------------------------------------------------

def _logical_signal_key(tag: str) -> str:
    """
    Strip channel-distinguishing suffixes to group sibling channels under one
    logical signal. E.g. PIT_1 and PIT_1_A -> 'PIT_1'; PIT1_A and PIT1_B ->
    'PIT1'. Conservative: only removes trailing _A/_B and a trailing _SIDE_x.
    """
    t = tag
    t = re.sub(r"_SIDE_[AB]$", "", t, flags=re.I)
    t = re.sub(r"_[AB]$", "", t, flags=re.I)
    return t.upper()


def select_live_channels(
    healths: dict[str, ChannelHealth],
) -> dict[str, str]:
    """
    Among sibling channels of the same logical signal, choose the live one
    EMPIRICALLY.

    Returns {logical_key: chosen_tag}. If multiple siblings are live (genuine
    redundant A/B trains both running), the one with the most numeric rows is
    chosen as primary, but both remain analysable - this map is for resolving
    dead/live duplicates, not for discarding real redundancy.
    """
    by_key: dict[str, list[ChannelHealth]] = {}
    for tag, h in healths.items():
        by_key.setdefault(_logical_signal_key(tag), []).append(h)

    chosen: dict[str, str] = {}
    for key, sibs in by_key.items():
        live = [h for h in sibs if h.cls is ChannelClass.LIVE]
        if live:
            # most-populated live channel is the representative
            best = max(live, key=lambda h: h.n_numeric)
            chosen[key] = best.tag
        else:
            # all siblings dead - keep the most-populated for reporting
            best = max(sibs, key=lambda h: h.n_numeric)
            chosen[key] = best.tag
    return chosen


def summarize_channel_health(healths: dict[str, ChannelHealth]) -> dict:
    """Counts by class, for reporting."""
    counts: dict[str, int] = {}
    for h in healths.values():
        counts[h.cls.value] = counts.get(h.cls.value, 0) + 1
    return counts
