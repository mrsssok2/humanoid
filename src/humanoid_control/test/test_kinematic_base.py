"""Held-out tests (committed before the code): kinematic base integrator for the walking MVP (flag camera_walk_kinematic).

KINEMATIC MVP, clearly not walking: the base pose is integrated from /humanoid/base/cmd_vel and SET directly
(Gazebo set_pose on a zero-gravity world, TF walk_odom -> pelvis); the legs stay locked, nothing balances or steps.
Spec (humanoid_control.kinematic_base, pure Python):
  KinematicBase(z, cmd_timeout_s, x=0, y=0, yaw=0)
    command(t, (vx, vy, wz))   body-frame velocity (x forward, y left, wz CCW), stamped t
    step(t) -> BasePose(x, y, z, yaw) integrated from the previous step time with the latest command; a command
      older than cmd_timeout_s counts as zero (a dead safety node / dropped link stops the base). Exact for
      constant (v, wz) over a step (arc integration). z never changes. The first step only sets the time.
  yaw_to_quat(yaw) -> (x, y, z, w)
"""
from __future__ import annotations

import math

import pytest

from humanoid_control.kinematic_base import KinematicBase, yaw_to_quat


def run(kb, v, secs, dt=0.02, t0=0.0, refresh=True):
    t = t0
    kb.command(t, v)
    p = kb.step(t)
    while t < t0 + secs - 1e-9:
        t += dt
        if refresh:
            kb.command(t, v)
        p = kb.step(t)
    return p, t


def test_forward_and_lateral():
    kb = KinematicBase(z=0.8, cmd_timeout_s=0.3)
    p, t = run(kb, (0.2, 0.0, 0.0), 1.0)
    assert (p.x, p.y, p.z) == pytest.approx((0.2, 0.0, 0.8), abs=1e-6)
    p, _ = run(kb, (0.0, -0.1, 0.0), 2.0, t0=t)
    assert (p.x, p.y) == pytest.approx((0.2, -0.2), abs=1e-6)


def test_body_frame_after_turn():
    kb = KinematicBase(z=0.8, cmd_timeout_s=0.3, yaw=math.pi / 2)
    p, _ = run(kb, (0.2, 0.0, 0.0), 1.0)
    assert (p.x, p.y) == pytest.approx((0.0, 0.2), abs=1e-6)          # facing +y: forward is +y


def test_arc_exact():
    kb = KinematicBase(z=0.8, cmd_timeout_s=0.3)
    p, _ = run(kb, (0.5, 0.0, 0.5), 2 * math.pi, dt=math.pi / 30)               # half circle of radius 1 (wz T = pi)
    assert (p.x, p.y, p.yaw) == pytest.approx((0.0, 2.0, math.pi), abs=1e-6)


def test_stale_command_stops():
    kb = KinematicBase(z=0.8, cmd_timeout_s=0.3)
    p, _ = run(kb, (0.2, 0.0, 0.0), 2.0, refresh=False)
    assert p.x == pytest.approx(0.2 * 0.3, abs=0.02 * 0.2 + 1e-6)       # moved only until the command went stale


def test_zero_command_holds():
    kb = KinematicBase(z=0.8, cmd_timeout_s=0.3, x=1.0, y=2.0, yaw=0.5)
    p, _ = run(kb, (0.0, 0.0, 0.0), 1.0)
    assert (p.x, p.y, p.yaw) == pytest.approx((1.0, 2.0, 0.5))


def test_quat():
    assert yaw_to_quat(0.0) == pytest.approx((0, 0, 0, 1))
    assert yaw_to_quat(math.pi / 2) == pytest.approx((0, 0, math.sqrt(0.5), math.sqrt(0.5)))
