"""Held-out tests (committed before the code): FULL-BODY emulator base POSITION from the operator's hip displacement
(flag camera_full_body). KINEMATIC: the base is set directly.

Spec (humanoid_teleop.body_follow, pure Python):
  load_body_follow_config(path=None) -> BodyFollowConfig (src/humanoid_teleop/config/body_follow.yaml: torso_m,
    vfov_deg, calib_s, calib_max_spread, deadband_m, u_per_m, min_visibility; fails closed)
  displacement_m(obs, neutral_obs, cfg) -> (forward, left) metres, pinhole model from the image anchor:
    left    = (hip_x - hip_x0) * torso_m / torso_len            (operator's left = image right -> robot LEFT)
    forward = torso_m / (2 tan(vfov/2)) * (1 / torso_len0 - 1 / torso_len)   (closer = bigger torso = forward)
  BasePositionFollower(cfg): update(t, obs | None) -> FollowState(target (x, y) | None, state calibrating|active|held);
    neutral = median over calib_s of still frames; pose lost -> hold the last target (the robot stays put).
  intent(target, base_xy, cfg) -> (ux, uy, 0.0): per axis 0 inside deadband_m, else u_per_m x error, clipped to
    [-1, 1] (a fraction of safety.yaml walk.max_speed; the safety node scales, clamps, and zeroes on stop).
"""
from __future__ import annotations

import math

import pytest

from humanoid_teleop.body_follow import (BasePositionFollower, displacement_m, intent, load_body_follow_config)
from humanoid_teleop.walk import WalkObservation

CFG = load_body_follow_config()
D0, Y0 = 2.5, 0.62


def at(left_m=0.0, dist=D0):
    """Anchor seen by a pinhole camera for an operator `left_m` to their left at distance `dist`."""
    k = 2 * math.tan(math.radians(CFG.vfov_deg) / 2)
    return WalkObservation(0.889 + left_m / (k * dist), Y0, CFG.torso_m / (k * dist), 0.99)


@pytest.mark.parametrize("left,fwd", [(0.3, 0.0), (-0.3, 0.0), (0.0, 0.4), (0.0, -0.4), (0.2, 0.3)])
def test_displacement_metres(left, fwd):
    f, l = displacement_m(at(left, D0 - fwd), at(), CFG)
    assert f == pytest.approx(fwd, abs=0.03) and l == pytest.approx(left, abs=0.03)


def run(fol, o, secs, t=0.0):
    out = None
    for _ in range(int(secs * 30)):
        out = fol.update(t, o)
        t += 1 / 30
    return out, t


def test_follow_calibrate_step_and_hold():
    fol = BasePositionFollower(CFG)
    out, t = run(fol, at(), 0.3)
    assert out.state == "calibrating" and out.target is None
    out, t = run(fol, at(), CFG.calib_s + 0.5, t)
    assert out.state == "active" and out.target == pytest.approx((0.0, 0.0), abs=1e-9)
    out, t = run(fol, at(0.3, D0 - 0.4), 1.0, t)
    assert out.target == pytest.approx((0.4, 0.3), abs=0.03)
    h = fol.update(t, None)
    assert h.state == "held" and h.target == out.target
    h = fol.update(t + 5, WalkObservation(0.889, Y0, 0.3, CFG.min_visibility * 0.5))
    assert h.state == "held" and h.target == out.target


def test_moving_during_calibration():
    fol = BasePositionFollower(CFG)
    t = 0.0
    for k in range(int(3 * CFG.calib_s * 30)):
        out = fol.update(t, at(0.3 * math.sin(k / 3)))
        t += 1 / 30
    assert out.state == "calibrating"


def test_intent():
    assert intent((0.0, 0.0), (0.0, 0.0), CFG) == (0.0, 0.0, 0.0)
    assert intent((CFG.deadband_m * 0.5, -CFG.deadband_m * 0.5), (0.0, 0.0), CFG) == (0.0, 0.0, 0.0)
    ux, uy, uw = intent((0.0, 0.3), (0.0, 0.0), CFG)
    assert ux == 0.0 and uy > 0 and uw == 0.0
    ux, uy, _ = intent((-5.0, 5.0), (0.0, 0.0), CFG)
    assert ux == -1.0 and uy == 1.0
    ux, _, _ = intent((0.2, 0.0), (0.1, 0.0), CFG)
    assert ux == pytest.approx(min(1.0, CFG.u_per_m * 0.1))
