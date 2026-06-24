"""
Friendly signal-name mapping, adopted from ERMA FIRST's own ``parsing.py`` so
this application labels signals identically to their existing tooling.

The mapping resolves the many raw tag spellings (across PLC vendors, system
generations, and A/B sides) to a single human-readable name per logical signal.
We keep only the log-signal mappings here (alarm-folder aliases live with the
alarm logic). The resolver normalises punctuation/case so minor spelling
variants still match.
"""

from __future__ import annotations

import re
from typing import Dict, List

UNMAPPED_LABEL = "Unmapped"

# Adopted verbatim from ERMA's CATEGORY_ALIASES (log signals only).
CATEGORY_ALIASES: Dict[str, List[str]] = {
    "Amperage Cell A": ["AMP_FB_TR_1_A_SIDE_A", "AMP_FB_TR_1_A_SIDE_B", "AMP_CELL_1_A", "AMP_CELL_A", "AMP_CELL_3", "AMPERE_CELL_A"],
    "Amperage Cell B": ["AMP_FB_TR_2_A_SIDE_A", "AMP_FB_TR_2_A_SIDE_B", "AMP_CELL_2_A", "AMP_CELL_B", "AMP_CELL_4", "AMPERE_CELL_B"],
    "Amperage Cell C": ["AMP_FB_TR_3_A_SIDE_A", "AMP_FB_TR_3_A_SIDE_B", "AMP_CELL_3_A", "AMP_CELL_C", "AMPERE_CELL_C"],
    "Voltage A": ["VOLT_TR_1_MF_A_SIDE_A", "VOLT_TR_1_MF_A_SIDE_B", "VOLT_CELL_1_MF_A", "VOLT_CELL_A", "VOLTAGE_CELL_3", "VOLTAGE_A"],
    "Voltage B": ["VOLT_TR_2_MF_A_SIDE_A", "VOLT_TR_2_MF_A_SIDE_B", "VOLT_CELL_2_MF_A", "VOLTAGE_CELL_B", "VOLTAGE_CELL_4", "VOLTAGE_B"],
    "Voltage C": ["VOLT_TR_3_MF_A_SIDE_A", "VOLT_TR_3_MF_A_SIDE_B", "VOLT_CELL_3_MF_A", "VOLTAGE_CELL_C", "VOLTAGE_C"],
    "Ballast Hours": ["BALL_HOUR_A", "BALL_HOUR_B", "BAL_HOUR_COUNTER"],
    "Deballast Hours": ["DEB_HOUR_A", "DEB_HOUR_B", "DEBHOUR"],
    "Dosing rate DP1": ["DOSING_RATE_1_A", "DOSING_RATE_1_B", "DOSING_RATE", "DP1"],
    "Dosing rate DP2": ["DOSING_RATE_2_A", "DOSING_RATE_2_B", "DOSING_RATE2", "DP2"],
    "Dosing rate DP3": ["DOSING_RATE_3_A", "DOSING_RATE_3_B", "DOSING_RATE3"],
    "Differential Pressure (P1-P3)": ["DPT_FILTER_A", "DPT_FILTER_B", "DPT_FILTER"],
    "Differential Pressure (Filter)": ["DIFF_PRESS_PI1_PI3_A", "DIFF_PRESS_PI1_PI3_B", "PIT1_PIT2_DPT_HYDAC"],
    "Differential Pressure (APT)": ["DIFF_PRESS_PI1_PI2_APT_A", "DIFF_PRESS_PI1_PI2_APT_B", "DPT_FILTER_APT"],
    "Flushing Times BWTS": ["FLUSHING_TIMES_A", "FLASHING_TIMES", "FLUSHING_TIMES"],
    "Flushing Times (APT)": ["FLUSHING_TIMES_APT"],
    "Flow Switch A": ["FLOW_SWITCH_1_A", "FLOW_SWITCH_1_B"],
    "Flow Switch B": ["FLOW_SWITCH_2_A", "FLOW_SWITCH_2_B"],
    "Flow Meter": ["FM_1_A", "FM_1_B", "FM_1", "FM_2", "Q_IN"],
    "H2": ["H2_A", "H2_B", "H2"],
    "Gas Sensor": ["GAS_SENSOR"],
    "Pressure Inlet APT": ["PIT1_APT_A", "P_IN_APT_FILTER"],
    "Pressure Outlet APT": ["PIT2_APT_A", "P_OUT_APT_FILTER"],
    "Pressure Inlet BWTS (P1)": ["PIT1_A", "PIT1_B", "PI1", "PI4", "P_IN"],
    "Pressure Outlet BWTS (P2)": ["PIT2_A", "PIT2_B", "PI2", "PI5", "P_OUT"],
    "Pressure After Filter BWTS (P3)": ["PIT3_A", "PIT3_B", "PI3", "PI6"],
    "Pressure Flushing Line BWTS (P4)": ["PIT4_A", "PIT4_B"],
    "Conductivity A": ["SMD1_A", "SMD1_B", "SMD1", "SMD"],
    "Conductivity APT A": ["SMD1_APT_A", "SMD2"],
    "Conductivity APT B": ["SMD2_APT_B", "SMD1_APT_B"],
    "Temperature A": ["TEMP_1_A", "TEMP_1_B", "TEMP1", "TEMP3"],
    "Temperature B": ["TEMP_2_A", "TEMP_2_B", "TEMP2", "TEMP4"],
    "Temperature C": ["TEMP_3_A", "TEMP_3_B", "TEMP3"],
    "TRO 1": ["TRO_1_A", "TRO_1", "TRO_1_B"],
    "TRO 2": ["TRO_2_A", "TRO_2X", "TRO_2", "TRO_3"],
    "TRO 3": ["TRO_3_A"],
    "TRO 4": ["TRO_4_A"],
    "TRO 5": ["TRO_5_A"],
    "TRO 6": ["TRO_6_A"],
    "V1-02 Command": ["V1_02_CMD_A", "V2_02_CMD"],
    "V1-02 Feedback": ["V1_02_FEEDBACK_A", "V2_02_FEEDBACK", "V1_02_FEEDBACK", "V1_02_FEEBACK"],
    "V1-03 Command": ["V1_03_CMD_A", "V2_03_CMD"],
    "V1-03 Feedback": ["V1_03_FEEDBACK_A", "V2_03_FEEDBACK", "V1_03_FEEDBACK", "V1_03_FEEBACK", "FCV"],
    "V6-01 Command": ["V6_01_CMD_A", "V6_01_CMD"],
    "V6-01 Feedback": ["V6_01_FEEDBACK_A", "V6_01_FEEDBACK"],
}

# Folder-name aliases (some datasets name signal folders differently).
FIXED_FOLDER_ALIASES: Dict[str, List[str]] = {
    "Voltage A": ["TR1_Volts"], "Voltage B": ["TR2_Volts"], "Voltage C": ["TR3_Volts"],
    "Amperage Cell A": ["TR1_Amps"], "Amperage Cell B": ["TR2_Amps"], "Amperage Cell C": ["TR3_Amps"],
    "Flow Meter": ["FM1"], "H2": ["H2"],
    "Pressure Inlet BWTS (P1)": ["PIT_1"], "Pressure Outlet BWTS (P2)": ["PIT_2"],
    "Pressure After Filter BWTS (P3)": ["PIT_3"],
    "Dosing rate DP1": ["DP1"], "Dosing rate DP2": ["DP2"],
    "Differential Pressure (Filter)": ["DPT"], "Conductivity A": ["SMD"],
    "Temperature A": ["T1"], "Temperature B": ["T2"],
    "TRO 1": ["TRO_1"], "TRO 2": ["TRO_2"],
    "V1-02 Feedback": ["V1-02", "V2-02"], "V1-03 Feedback": ["V1-03", "V2-03"],
    "V6-01 Feedback": ["V6-01"],
}

for _friendly, _aliases in FIXED_FOLDER_ALIASES.items():
    CATEGORY_ALIASES.setdefault(_friendly, [])
    for _a in _aliases:
        if _a not in CATEGORY_ALIASES[_friendly]:
            CATEGORY_ALIASES[_friendly].append(_a)


def _normalize(raw: str) -> str:
    return re.sub(r"[^A-Z0-9]+", " ", str(raw or "").upper()).strip()


# Build a normalised exact-match lookup.
_EXACT: Dict[str, str] = {}
for _friendly, _aliases in CATEGORY_ALIASES.items():
    _EXACT[_normalize(_friendly)] = _friendly
    for _a in _aliases:
        _EXACT[_normalize(_a)] = _friendly


def map_signal_name(raw_name: str):
    """
    Resolve a raw tag or folder name to its ERMA friendly name.

    Tries exact (normalised) match first, then a word-boundary alias search.
    Returns ``None`` if nothing matches, so callers can fall back to the raw tag
    (``map_signal_name(tag) or tag``) rather than displaying a placeholder.
    """
    norm = _normalize(raw_name)
    if not norm:
        return None
    if norm in _EXACT:
        return _EXACT[norm]
    # word-boundary alias search
    for friendly, aliases in CATEGORY_ALIASES.items():
        nf = _normalize(friendly)
        if re.search(r"\b" + re.escape(nf) + r"\b", norm):
            return friendly
        for alias in aliases:
            na = _normalize(alias)
            if na and re.search(r"\b" + re.escape(na) + r"\b", norm):
                return friendly
    return None
