"""Held-out tests (before implementation) for the mode manager core and the day-1 metrics.

ModeManager(flags).request(mode, motion_running=False) -> Decision(ok, reason, actions)
  modes: idle | camera | command | teach. idle is always allowed; others need their flag
  (camera_mode, command_mode, teach_mode). Leaving a mode while motion is running first emits "stop_motion".
  accepts(source): camera/teach accept "teleop", command accepts "brain", idle accepts nothing.
metrics.tracking_error(t_cmd, q_cmd, t_state, q_state, max_lag_s) -> {rms_deg, max_deg, lag_s}
metrics.percentiles(values_ms) -> {p50, p95, p99, max, n}
"""
import numpy as np
import pytest

from humanoid_control.metrics import percentiles, tracking_error
from humanoid_control.mode_manager import ModeManager

ON = {"camera_mode": True, "command_mode": True, "teach_mode": True}


def test_default_idle_and_sources():
    m = ModeManager(ON)
    assert m.mode == "idle" and not m.accepts("teleop") and not m.accepts("brain")
    assert m.request("camera").ok and m.accepts("teleop") and not m.accepts("brain")
    assert m.request("command").ok and m.accepts("brain") and not m.accepts("teleop")
    assert m.request("teach").ok and m.accepts("teleop")


def test_flags_gate_modes_but_not_idle():
    m = ModeManager({})
    d = m.request("camera")
    assert not d.ok and "camera_mode" in d.reason and m.mode == "idle"
    assert m.request("idle").ok


def test_unknown_mode_refused():
    m = ModeManager(ON)
    assert not m.request("god_mode").ok and m.mode == "idle"


def test_leaving_mode_with_motion_stops_first():
    m = ModeManager(ON)
    m.request("command")
    d = m.request("camera", motion_running=True)
    assert d.ok and d.actions[0] == "stop_motion" and d.actions[-1] == "mode:camera"
    d = m.request("camera")
    assert d.ok and d.actions == []          # same mode: no-op


def test_tracking_error_recovers_lag_and_error():
    t = np.arange(0, 4, 0.01)
    q = np.column_stack([0.5 * np.sin(2 * np.pi * 0.5 * t), 0.2 * np.cos(t)])
    lag = 0.06
    ts = t + lag
    r = tracking_error(t, q, ts, q, max_lag_s=0.2)
    assert r["lag_s"] == pytest.approx(lag, abs=0.011)
    assert r["rms_deg"] < 0.5 and r["max_deg"] < 1.5
    r2 = tracking_error(t, q, t, q + np.radians(2.0), max_lag_s=0.0)
    assert r2["rms_deg"] == pytest.approx(2.0, abs=1e-6)


def test_percentiles():
    p = percentiles(list(range(1, 101)))
    assert p["n"] == 100 and p["p50"] == pytest.approx(50.5) and p["max"] == 100
