"""
Smoke tests for the ballast-health analysis pipeline.

These check that the core modules import and that the key analysis primitives
behave sanely. They do NOT require any vessel data - they use small synthetic
inputs - so they can run in CI or on a fresh checkout.

Run:
    python -m pytest tests/
or simply:
    python tests/test_smoke.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_imports():
    """All analysis modules import cleanly."""
    from ballast_health.analysis import (
        signal_reference, signal_names, channel_health, segmentation,
        within_operation, event_features, compare_operations, across_operation,
        noise_gate, sensor_expectations, common_mode, interpretation,
        alarm_parser, alarm_correlation, engine,
    )
    from ballast_health.io import readers, discovery
    from ballast_health.ui import theme
    assert engine.EngineConfig().baseline_mode == "similarity"


def test_signal_classification():
    """Both naming schemes classify correctly."""
    from ballast_health.analysis.signal_reference import classify_tag, SignalKind
    assert classify_tag("PIT_1") is SignalKind.PRESSURE       # underscore scheme
    assert classify_tag("PIT1_A") is SignalKind.PRESSURE      # no-underscore scheme
    assert classify_tag("H2_A") is SignalKind.HYDROGEN
    assert classify_tag("SMD_A") is SignalKind.CONDUCTIVITY


def test_signal_loss_detection():
    """4-20mA signal-loss floor vs valid vacuum."""
    from ballast_health.analysis.signal_reference import looks_like_signal_loss
    assert looks_like_signal_loss("PIT1_A", -3.5) is True     # cut wire
    assert looks_like_signal_loss("PIT1_A", -0.2) is False    # valid vacuum
    assert looks_like_signal_loss("PIT1_A", 2.5) is False     # normal


def test_channel_health_dead_vs_live():
    """Dead base channel vs live channel."""
    from ballast_health.analysis.channel_health import assess_channel, ChannelClass
    dead = assess_channel("PIT_1", np.concatenate([np.full(50, -3.5), np.zeros(50)]))
    assert dead.cls is ChannelClass.DEAD_SIGNAL_LOSS
    live = assess_channel("PIT_1_A", np.linspace(-0.5, 4.0, 100))
    assert live.cls is ChannelClass.LIVE


def test_robust_z_fallback():
    """Robust scale falls back gracefully when MAD collapses."""
    from ballast_health.analysis.compare_operations import robust_scale_with_fallback
    # all identical -> no spread
    assert robust_scale_with_fallback(np.array([5.0, 5.0, 5.0])) == 0.0
    # has spread -> positive
    assert robust_scale_with_fallback(np.array([1.0, 2.0, 3.0, 4.0])) > 0


def test_quality_codes():
    """Quality code mapping (1=ok, 0/2=fault, 'Good'=ok)."""
    from ballast_health.analysis.signal_reference import quality_is_ok
    assert quality_is_ok("1") is True
    assert quality_is_ok("0") is False
    assert quality_is_ok("2") is False
    assert quality_is_ok("Good") is True


def test_date_format_disambiguation():
    """The tiered date detector: unambiguous value, variability, and ISO."""
    import os, tempfile
    from ballast_health.analysis.date_format import detect_date_format, DateDecision
    from ballast_health.io.readers import DateOrder, ExportFormat

    class _Src:
        def __init__(self, files): self.files = files
    class _Inv:
        def __init__(self, fmt, files):
            self.detected_format = fmt
            self.signals = {"s": _Src(files)}

    def _inv(dates, fmt=ExportFormat.DATA_RETRIEVAL):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "s.csv")
        with open(p, "w") as f:
            f.write("timestamp,value,quality\n")
            for ds in dates:
                f.write(f"{ds} 10:00:00,1.0,1\n")
        return _Inv(fmt, [p])

    # Tier 1: a value past 12 settles it
    r = detect_date_format(_inv(["06/27/2024", "06/28/2024"]))
    assert r.order is DateOrder.MDY and r.decision is DateDecision.DETECTED
    # Tier 3: short span, day field varies more -> inferred
    r = detect_date_format(_inv(["04/03/2024", "04/04/2024", "04/05/2024"]))
    assert r.order is DateOrder.MDY and r.decision is DateDecision.INFERRED
    # Tier 4: single day + unknown export -> must ask the user
    r = detect_date_format(_inv(["04/05/2024"], fmt=ExportFormat.UNKNOWN))
    assert r.needs_user_choice


def test_alarm_always_critical():
    """Manual-grounded always-critical codes are honoured."""
    from ballast_health.analysis.alarm_parser import is_always_critical_code, code_family
    assert is_always_critical_code("S001") is True     # gas detection
    assert is_always_critical_code("P012") is True     # high hydrogen
    assert is_always_critical_code("P027") is True      # transformer trip
    assert is_always_critical_code("E026") is False     # broken wire (not always critical)
    assert code_family("P004") == "P"
    assert code_family("S001") == "S"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {fn.__name__}: {e}")
    print(f"\n{passed}/{len(fns)} tests passed")
    sys.exit(0 if passed == len(fns) else 1)
