"""Held-out tests (committed before the code): base height so the lowest foot stays on the floor (flag
camera_full_body). KINEMATIC: no contact physics; the pelvis height is set so a squat lowers the robot and a raised
knee keeps the other foot down.
Spec: humanoid_control.kinematic_base.ground_height(q_legs {joint: rad}, stand_z) -> z: pelvis height such that the
lower of the two ankle points (URDF FK, pelvis frame) is where it is at the stand pose (q = 0) with pelvis at stand_z.
"""
from __future__ import annotations

import numpy as np
import pytest

from humanoid_common.joints import LEG_JOINTS
from humanoid_common.kinematics import URDFModel
from humanoid_common.paths import G1PL_URDF
from humanoid_control.kinematic_base import ground_height

M = URDFModel(G1PL_URDF)
Z0 = 0.81


def ankle_z(q, side):
    ch = M.chain("pelvis", f"{side}_ankle_roll_link")
    return ch.fk(np.array([q.get(n, 0.0) for n in ch.joint_names])).joint_origin(f"{side}_ankle_pitch_joint")[2]


def q(**kw):
    d = dict.fromkeys(LEG_JOINTS, 0.0)
    d.update({f"{k}_joint": v for k, v in kw.items()})
    return d


def test_stand():
    assert ground_height(q(), Z0) == pytest.approx(Z0, abs=1e-9)


def test_knee_lift_keeps_other_foot_down():
    assert ground_height(q(left_hip_pitch=-1.4, left_knee=1.5), Z0) == pytest.approx(Z0, abs=1e-9)


def test_squat_lowers_by_the_leg_shortening():
    qq = q(left_hip_pitch=-1.0, left_knee=1.8, left_ankle_pitch=-0.8, right_hip_pitch=-1.0, right_knee=1.8,
           right_ankle_pitch=-0.8)
    z = ground_height(qq, Z0)
    assert z < Z0 - 0.15
    assert z + min(ankle_z(qq, "left"), ankle_z(qq, "right")) == pytest.approx(Z0 + ankle_z(q(), "left"), abs=1e-9)


def test_missing_joints_are_zero():
    assert ground_height({}, Z0) == pytest.approx(Z0)
