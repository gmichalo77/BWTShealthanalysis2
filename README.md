# Ballast Water Treatment System — Health Analysis

A period-analysis tool for assessing the health of an **ERMATECH GROUP** Ballast
Water Treatment System (BWTS) from its exported sensor data. Point it at one
vessel's data for a chosen time window; it detects the ballast/deballast
operations, checks each sensor's health, and surfaces anything unusual — with a
plain-language explanation and an honest status, rather than a bare "fault"
verdict.

It is a **decision-support tool, not an oracle**: it states what it observes,
explains what it might mean, and leaves the judgement to the engineer.

---

## What it does

- **Segments operations** — finds the windows where the system was actually
  running (ballast/deballast), so analysis happens on real operations, not idle
  periods (a vessel may be at sea for weeks between operations).
- **Checks sensor health** — automatically excludes structurally-dead channels
  (unpopulated PLC slots, permanently disconnected sensors), handling the
  different naming schemes across export formats.
- **Detects signal loss** — a 4-20 mA broken-wire reading (a characteristic
  negative value) is flagged as a fault, not treated as noise.
- **Finds anomalies in context** — compares each operation against operations of
  similar duration, and interprets findings against what each sensor type is
  physically expected to do. A flat temperature reading is normal; a flat flow
  reading during active pumping is not.
- **Distinguishes faults from sea-state** — when several hydraulic sensors move
  together, it raises a *mini-flag* noting a possible common-mode disturbance
  (vessel motion / sloshing / process), without asserting a cause.
- **Corroborates with alarms** — cross-references findings against the PLC alarm
  log, promoting findings that match a logged alarm and down-weighting those
  better explained as normal operational variation. Alarms are classified using
  the ERMATECH GROUP manual's own code families (component / process / connectivity /
  vessel-safety / APT), and safety-critical codes are always treated as critical.
- **Handles each ship's date format** — Modbus-exported CSVs can be day-first or
  month-first. The tool auto-detects the format per ship from the data; if the
  data can't settle it, it falls back to the export tool's convention and tells
  you it assumed, or asks you to choose when it genuinely can't tell.
- **Graphs** — an operation timeline (what happened this period, which operations
  were flagged), sensor traces for flagged operations (see the actual signal and
  judge it yourself), and across-operation trends (spot gradual change like a
  clogging filter).
- **PDF report** — generate a polished, branded report for the selected ship and
  period: health summary, findings with plain-language interpretations, the
  graphs, alarm summary, and sensor health — written for a ship engineer.

---

## Installation

Requires **Python 3.10+**.

```bash
# 1. (recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. install dependencies
pip install -r requirements.txt
```

## Running

```bash
streamlit run app.py
```

This opens the app in your browser (locally — your data never leaves your
machine). Then:

1. **Enter the path** to one vessel's exported data folder (the folder
   containing its `Log` and `Alarm` directories).
2. **Choose a period** (optional) — limiting the date range keeps the analysis
   fast and focused. Leave it off to analyse everything available.
3. **Run analysis** — review the results across the Overview, Findings,
   Operations, Sensor health, and Alarms tabs.

> **Input data:** the tool reads *already-extracted* export folders (not the raw
> `.rar` archives). Extract the vessel's export first, then point the tool at
> the resulting folder.

---

## Reading the results

Findings carry an honest **status**, not a yes/no verdict:

| Status | Meaning |
|---|---|
| **Likely fault** | Unexpected behaviour, corroborated (e.g. by a matching alarm). |
| **Signal loss** | 4-20 mA broken-wire / connection-loss pattern. Strong evidence; never down-weighted. |
| **Suspicious** | Unexpected for this sensor/context — worth attention. |
| **Explained / low concern** | Flagged, but explained (sensor normally stable, common-mode disturbance, different water source, etc.). |
| **Insufficient data** | Too few operations to judge reliably — reported as low-confidence. |

Severity is shown 0–1 and colour-coded (red = needs attention, amber = review,
grey = informational).

---

## Project structure

```
app.py                         Streamlit entry point
ballast_health/
  io/
    readers.py                 multi-format sensor-data reader
    discovery.py               dataset/folder inventory
  analysis/
    signal_reference.py        units, ranges, 4-20mA signal-loss logic
    signal_names.py            friendly signal names
    channel_health.py          dead-channel detection & live-channel selection
    segmentation.py            operation (ballast/deballast) detection
    within_operation.py        flatline / oscillation detectors
    event_features.py          per-operation step/spike features
    compare_operations.py      similarity-weighted comparative detector
    across_operation.py        drift / level-shift / fluctuation detectors
    noise_gate.py              suppresses point-detectors on noisy signals
    sensor_expectations.py     per-sensor-type physical expectations
    common_mode.py             common-mode (ship-motion) disturbance detection
    interpretation.py          context-aware interpretation layer
    alarm_parser.py            PLC alarm-log parsing (both export formats)
    alarm_correlation.py       correlate alarms to operations & findings
    date_format.py             per-ship date-format detection (DD/MM vs MM/DD)
    engine.py                  orchestrates the full analysis
  ui/
    theme.py                   ERMA palette & styling (one place to re-skin)
    views.py                   UI render functions
    charts.py                  the three graphs (timeline, traces, trends)
    report.py                  branded PDF report generator
requirements.txt
```

The analysis modules are independent and reusable — each can be lifted out and
used on its own.

---

## Configuration & tuning

Detection sensitivity is configurable (per detector and per sensor type) via
`EngineConfig` in `ballast_health/analysis/engine.py`. Defaults are deliberately
conservative to avoid over-flagging normal operational change. The comparison
baseline can be switched between:

- `similarity` (default) — compares each operation against operations of similar
  duration;
- `leave_one_out` — compares against all other operations equally;
- `prior_only` — compares against earlier operations only (simulates live
  monitoring).

---

## Notes & current scope

- Built and tuned on a small prototype dataset, then validated on a larger
  multi-year dataset. Findings on vessels with very few operations are reported
  as low-confidence by design.
- Linking findings to specific troubleshooting actions is designed-for but not
  yet implemented.
- This is offline period analysis, not live monitoring (no Modbus connector at
  this stage).
