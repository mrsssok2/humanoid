"""Held-out tests (before implementation): streaming gate + trajectory tracker + message conversion.

StreamGate(filter, rate_hz=50, stale_timeout=0.3).step(target, t_target, now, current) -> GateOut(command, status)
  status: ok | clamped | rate_limited | collision_hold | stale_hold | invalid
  * streaming never refuses the whole stream: it clamps to limits, rate-limits per step (velocity caps / rate),
    holds the last safe command on self-collision, stale input or invalid input.
TrajectoryTracker(final, t_start, duration, tol=0.05, settle=1.0).update(now, joints) -> running | done | aborted;
  cancel() -> cancelled. "done" needs BOTH the time elapsed and the joints within tol of the final point.
convert.clip_to_points / points_to_clip round-trip.
"""
import numpy as np
import pytest

from humanoid_safety.convert import clip_to_points, points_to_clip
from humanoid_safety.stream_gate import StreamGate
from humanoid_safety.tracker import TrajectoryTracker
from humanoid_safety.trajectory_filter import UPPER_BODY_JOINTS, VELOCITY_CAPS, SafetyFilter

ZERO = dict.fromkeys(UPPER_BODY_JOINTS, 0.0)


@pytest.fixture(scope="module")
def sf():
    return SafetyFilter()


def gate(sf):
    return StreamGate(sf, rate_hz=50, stale_timeout=0.3)


def test_small_target_passes_through(sf):
    g = gate(sf)
    tgt = {**ZERO, "left_elbow_joint": 0.02}
    out = g.step(tgt, t_target=1.0, now=1.01, current=ZERO)
    assert out.status == "ok" and out.command["left_elbow_joint"] == pytest.approx(0.02)


def test_limits_are_clamped_not_refused(sf):
    g = gate(sf)
    cur = dict(ZERO)
    for k in range(200):
        out = g.step({**ZERO, "neck_yaw_joint": 6.0}, t_target=k / 50, now=k / 50 + 0.01, current=cur)
        cur = out.command
    assert cur["neck_yaw_joint"] == pytest.approx(sf.limits["neck_yaw_joint"][1])
    assert out.status in ("clamped", "rate_limited")


def test_rate_limit_per_step_and_convergence(sf):
    g = gate(sf)
    cur = dict(ZERO)
    tgt = {**ZERO, "left_shoulder_pitch_joint": -1.5}
    cap = VELOCITY_CAPS["shoulder"] / 50
    steps = []
    for k in range(100):
        out = g.step(tgt, t_target=k / 50, now=k / 50 + 0.005, current=cur)
        steps.append(abs(out.command["left_shoulder_pitch_joint"] - cur["left_shoulder_pitch_joint"]))
        cur = out.command
    assert max(steps) <= cap + 1e-9
    assert cur["left_shoulder_pitch_joint"] == pytest.approx(-1.5, abs=1e-6)


def test_collision_target_holds_last_safe(sf):
    g = gate(sf)
    cur = dict(ZERO)
    hit = {**ZERO, "right_shoulder_pitch_joint": -0.6, "right_shoulder_roll_joint": 1.2, "right_elbow_joint": -1.0}
    statuses = []
    for k in range(150):
        out = g.step(hit, t_target=k / 50, now=k / 50 + 0.005, current=cur)
        assert sf.min_clearance(out.command)[0] >= 0, k      # never forwards a colliding pose
        statuses.append(out.status)
        cur = out.command
    assert "collision_hold" in statuses


def test_stale_and_invalid_hold(sf):
    g = gate(sf)
    cur = {**ZERO, "left_elbow_joint": 0.3}
    out = g.step({**ZERO, "left_elbow_joint": 0.35}, t_target=1.0, now=1.5, current=cur)
    assert out.status == "stale_hold" and out.command == cur
    out = g.step({**ZERO, "left_elbow_joint": float("nan")}, t_target=2.0, now=2.0, current=cur)
    assert out.status == "invalid" and out.command == cur
    out = g.step({"tail_joint": 1.0}, t_target=3.0, now=3.0, current=cur)
    assert out.status == "invalid"
    out = g.step(None, t_target=None, now=4.0, current=cur)
    assert out.status == "stale_hold"


def test_random_stream_always_within_limits_and_caps(sf):
    rng = np.random.default_rng(0)
    g = gate(sf)
    cur = dict(ZERO)
    for k in range(300):
        tgt = {n: float(rng.uniform(-3.5, 3.5)) for n in UPPER_BODY_JOINTS}
        out = g.step(tgt, t_target=k / 50, now=k / 50 + 0.002, current=cur)
        for n, v in out.command.items():
            lo, hi = sf.limits[n]
            assert lo - 1e-9 <= v <= hi + 1e-9
        assert sf.min_clearance(out.command)[0] >= 0
        cur = out.command


def test_tracker_done_needs_time_and_tolerance():
    final = {**ZERO, "left_elbow_joint": 0.5}
    tr = TrajectoryTracker(final, t_start=10.0, duration=2.0, tol=0.05, settle=1.0)
    assert tr.update(11.0, final) == "running"                  # too early, even if already there
    assert tr.update(12.1, {**final, "left_elbow_joint": 0.3}) == "running"   # in settle window, not there yet
    assert tr.update(12.5, {**final, "left_elbow_joint": 0.48}) == "done"


def test_tracker_aborts_when_never_reached_and_cancel():
    final = {**ZERO, "left_elbow_joint": 0.5}
    tr = TrajectoryTracker(final, t_start=0.0, duration=1.0, tol=0.05, settle=0.5)
    assert tr.update(1.6, ZERO) == "aborted"
    tr2 = TrajectoryTracker(final, t_start=0.0, duration=1.0)
    tr2.cancel()
    assert tr2.update(5.0, final) == "cancelled"


def test_clip_points_roundtrip():
    from humanoid_brain.motion import Clip
    names = list(UPPER_BODY_JOINTS)
    c = Clip(names, np.arange(5) / 30, np.random.default_rng(1).normal(size=(5, len(names))))
    jn, pts = clip_to_points(c)
    assert jn == names and len(pts) == 5 and pts[0][1] == 0.0
    back = points_to_clip(jn, pts)
    np.testing.assert_allclose(back.positions, c.positions)
    np.testing.assert_allclose(back.times, c.times)
