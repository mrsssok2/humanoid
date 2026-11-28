"""Held-out tests (committed before the code): full-body emulator v2, base position from the FEET (flag camera_full_body).
KINEMATIC: no contact physics, no balance; the base pose is computed and set.

Live session 4 (2026-11-28): shaking the hips made the robot walk, because the base followed the hip centre. Spec:
humanoid_teleop.retarget.foot_lock.FootLock(cfg = load_foot_lock_config()), update(q_legs, R_base, flight_m) ->
BaseState(pos (x, y, z), stance 'left' | 'right' | 'both', steps int, feet {side: world ankle xyz})
  * ankle points from the URDF FK of q_legs (pelvis frame), rotated by R_base (pelvis orientation in the world);
  * a foot is LIFTED when its ankle is more than cfg.lift_m above the other one; the feet that are down are locked at
    their world xy; the pelvis xy follows from the locked feet (mean of the down feet); a lifted foot that comes down
    is re-locked where it is (a step: steps += 1 if it landed more than cfg.step_min_m from its last lock);
  * z: the lower ankle stays at its standing height (stand_z + ankle height at q = 0), plus flight:
    max(0, flight_m - cfg.flight_deadband_m), flight_m = pelvis rise not explained by the legs (from the image);
  * first update: pelvis at (0, 0, contact z).
So: hips shaken over planted feet -> no foot moves, no step, the base comes back to where it started; a step to the
operator's LEFT (left foot lifts, moves +y, lands, then the right foot) -> base +y (robot's LEFT), steps == 2.
"""
from __future__ import annotations

import numpy as np
import pytest

from synthetic_legs import leg_points, legs_for
from humanoid_teleop.retarget.foot_lock import FootLock, load_foot_lock_config

CFG = load_foot_lock_config()
A0 = {s: leg_points({}, s)["ankle"] for s in ("left", "right")}       # ankle in the pelvis frame at stand
Z0 = CFG.stand_z
FLOOR = Z0 + A0["left"][2]                                             # world ankle height when standing
FEET0 = {s: np.array([A0[s][0], A0[s][1], FLOOR]) for s in A0}


def drive(fl, frames):
    out = []
    for pelvis, yaw, feet, flight in frames:
        q, R = legs_for(pelvis, yaw, feet)
        out.append((pelvis, feet, fl.update(q, R, flight)))
    return out


def test_stand():
    fl = FootLock(CFG)
    (_, _, s), = drive(fl, [((0, 0, Z0), 0.0, FEET0, 0.0)])
    assert s.pos == pytest.approx((0.0, 0.0, Z0), abs=1e-6) and s.steps == 0 and s.stance == "both"


def test_hip_shake_in_place_does_not_walk():
    fl = FootLock(CFG)
    zb = Z0 - 0.04                                                     # knees slightly bent, as when shaking hips
    frames = [((0.06 * np.sin(k / 4), 0.02 * np.sin(k / 3), zb), 0.15 * np.sin(k / 5), FEET0, 0.0) for k in range(150)]
    frames.append(((0, 0, zb), 0.0, FEET0, 0.0))
    res = drive(fl, frames)
    for pelvis, _, s in res:
        assert s.pos[:2] == pytest.approx(pelvis[:2], abs=0.01)            # pelvis moves over the planted feet ...
        for side in FEET0:
            assert s.feet[side][:2] == pytest.approx(FEET0[side][:2], abs=0.01)   # ... no foot moves
        assert s.steps == 0
    assert res[-1][2].pos[:2] == pytest.approx((0.0, 0.0), abs=0.01)


def step_frames(dy=0.0, dx=0.0, n=15):
    """Operator steps (dx, dy): lead foot lifts, moves, lands; pelvis shifts; trail foot follows."""
    lead, trail = ("left", "right") if dy >= 0 else ("right", "left")
    f = {s: FEET0[s].copy() for s in FEET0}
    zb = Z0 - 0.08                         # knees bent 8 cm: the G1+ leg (0.606 m hip roll -> ankle) must reach
    p = np.array([0.0, 0.0, zb])
    fr = []
    for side in (lead, trail):
        start = f[side].copy()
        for k in range(1, n + 1):                                      # swing
            a = k / n
            h = min(1.0, max(0.0, (a - 0.25) / 0.5))                   # moves sideways only while clearly lifted
            h = h * h * (3 - 2 * h)
            f[side] = start + np.array([dx * h, dy * h, 0.06 * np.sin(np.pi * a)])
            fr.append((p.copy(), 0.0, {s: f[s].copy() for s in f}, 0.0))
        if side == lead:
            p0 = p.copy()
            for k in range(1, n + 1):                                  # weight shift onto the lead foot
                p = p0 + np.array([dx, dy, 0.0]) * k / n
                fr.append((p.copy(), 0.0, {s: f[s].copy() for s in f}, 0.0))
    return fr


@pytest.mark.parametrize("dx,dy", [(0.0, 0.2), (0.0, -0.2), (0.25, 0.0), (-0.25, 0.0)])
def test_steps_move_the_base_with_the_feet(dx, dy):
    fl = FootLock(CFG)
    drive(fl, [((0, 0, Z0 - 0.08), 0.0, FEET0, 0.0)])
    res = drive(fl, step_frames(dy=dy, dx=dx))
    s = res[-1][2]
    assert s.pos[:2] == pytest.approx((dx, dy), abs=0.02)
    assert s.steps == 2
    lead = "left" if dy > 0 else ("right" if dy < 0 else None)
    if lead:                                                           # the robot's lead foot is on the operator's side
        assert np.sign(s.feet[lead][1] - FEET0[lead][1]) == np.sign(dy)


def test_knee_lift_keeps_base():
    fl = FootLock(CFG)
    drive(fl, [((0, 0, Z0), 0.0, FEET0, 0.0)])
    lifted = dict(FEET0)
    lifted["left"] = FEET0["left"] + np.array([0.15, 0.0, 0.25])
    res = drive(fl, [((0, 0, Z0), 0.0, lifted, 0.0)] * 10)
    s = res[-1][2]
    assert s.stance == "right" and s.pos == pytest.approx((0.0, 0.0, Z0), abs=0.005)


def test_squat_lowers_and_jump_flies():
    fl = FootLock(CFG)
    res = drive(fl, [((0, 0, Z0 - 0.2), 0.0, FEET0, 0.0)])
    assert res[-1][2].pos[2] == pytest.approx(Z0 - 0.2, abs=0.005)          # feet stay on the floor
    res = drive(fl, [((0, 0, Z0), 0.0, FEET0, 0.2)])
    assert res[-1][2].pos[2] == pytest.approx(Z0 + 0.2 - CFG.flight_deadband_m, abs=0.005)
    res = drive(fl, [((0, 0, Z0), 0.0, FEET0, CFG.flight_deadband_m * 0.5)])
    assert res[-1][2].pos[2] == pytest.approx(Z0, abs=0.005)               # small bobbing is not a jump
