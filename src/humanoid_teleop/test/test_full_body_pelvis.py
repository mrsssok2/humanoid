"""Held-out tests (committed before the code): full-body emulator v2, pelvis orientation + waist + pelvis height.

Live session 4: "hips don't bend/twist like mine". The retargeter's pelvis frame drops the hip-line tilt
(robot pelvis upright), and the sway path put ABSOLUTE hip angles on the waist. Spec (humanoid_teleop.retarget.pelvis):
  operator_pelvis_frame(P_robot) -> 3x3: y = right hip -> left hip (WITH its tilt), z = up made orthogonal: the pelvis
    yaw and roll the robot base copies (pitch is not observable from the hips: 0).
  pelvis_yaw_roll(R) -> (yaw, roll); + yaw = turned to the operator's left, + roll = left hip up.
  Waist = CHEST relative to PELVIS (shoulder line vs hip line twist, lateral bend, lean): Retargeter(use_torso=True)
    .retarget(..., pelvis=operator_pelvis_frame(P)) -> waist joints; shoulders turned left vs the hips -> + waist yaw.
    Hips shaken (pelvis yaw / roll) under a still chest -> the robot base rotates with the pelvis and the waist turns
    the opposite way, so the robot's torso stays still in the world (torso world = R_base . waist).
  PelvisHeight(cfg).update(t, obs, neutral) -> pelvis rise in m from the image anchor (pinhole like body_follow:
    rise = -(hip_y - hip_y0) * torso_m / torso_len), One-Euro filtered: at rest with +-1 cm jitter the output std is
    < 0.4 cm; after a 0.2 m jump step it is within 0.05 m of it 0.1 s later (fast moves, little lag).
"""
from __future__ import annotations

import numpy as np
import pytest

import synthetic_poses as sp
from humanoid_common.kinematics import URDFModel
from humanoid_common.paths import G1PL_URDF
from humanoid_teleop.retarget import RetargetConfig, Retargeter
from humanoid_teleop.retarget.landmarks import mp_to_robot
from humanoid_teleop.retarget.pelvis import PelvisHeight, load_pelvis_config, operator_pelvis_frame, pelvis_yaw_roll
from humanoid_teleop.walk import WalkObservation

M = URDFModel(G1PL_URDF)
TORSO = M.chain("pelvis", "torso_link")


def rolled(p, r):
    P = np.asarray(p) @ np.linalg.inv(sp.ROBOT_TO_MP).T
    return (P @ sp.rx(r).T) @ sp.ROBOT_TO_MP.T


def waist(pose):
    rt = Retargeter(RetargetConfig(str(G1PL_URDF), smoothing=False, use_torso=True))
    R = operator_pelvis_frame(mp_to_robot(pose))
    return R, dict(rt.retarget(pose, visibility=np.ones(33), pelvis=R).joints)


def test_pelvis_frame_yaw_roll():
    assert pelvis_yaw_roll(operator_pelvis_frame(mp_to_robot(sp.make_pose()))) == pytest.approx((0, 0), abs=1e-6)
    y, r = pelvis_yaw_roll(operator_pelvis_frame(mp_to_robot(sp.make_pose(pelvis_yaw=0.3))))
    assert y == pytest.approx(0.3, abs=0.01) and r == pytest.approx(0, abs=0.01)
    y, r = pelvis_yaw_roll(operator_pelvis_frame(mp_to_robot(rolled(sp.make_pose(), 0.2))))
    assert r == pytest.approx(0.2, abs=0.01)


def test_shoulders_twisted_left_vs_hips_is_positive_waist_yaw():
    _, q = waist(sp.make_pose(torso_ypr=(0.4, 0.0, 0.0)))
    assert q["waist_yaw_joint"] == pytest.approx(0.4, abs=0.03)


def test_lean_forward_is_waist_pitch():
    _, q = waist(sp.make_pose(torso_ypr=(0.0, 0.0, 0.3)))
    assert q["waist_pitch_joint"] == pytest.approx(0.3, abs=0.03)


def test_hip_shake_under_still_chest_keeps_torso_still():
    """Pelvis yawed 0.3 under a chest that stays facing the camera: base yaw 0.3, waist yaw -0.3, torso still."""
    pose = sp.make_pose(pelvis_yaw=0.3, torso_ypr=(-0.3, 0.0, 0.0))
    R, q = waist(pose)
    yaw, _ = pelvis_yaw_roll(R)
    assert yaw == pytest.approx(0.3, abs=0.02) and q["waist_yaw_joint"] == pytest.approx(-0.3, abs=0.03)
    c, s = np.cos(yaw), np.sin(yaw)
    Rb = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    T = Rb @ TORSO.fk(np.array([q[n] for n in TORSO.joint_names])).tip[:3, :3]
    assert T[:, 0] == pytest.approx([1, 0, 0], abs=0.03)                   # torso faces the camera as the chest does


def test_hip_roll_under_still_chest():
    pose = rolled(sp.make_pose(), 0.15)
    P = mp_to_robot(pose)
    P[[11, 12]] = mp_to_robot(sp.make_pose())[[11, 12]]                     # shoulders level (chest still)
    pose = P @ sp.ROBOT_TO_MP.T
    R, q = waist(pose)
    assert pelvis_yaw_roll(R)[1] == pytest.approx(0.15, abs=0.02)
    assert q["waist_roll_joint"] == pytest.approx(-0.15, abs=0.04)


CFG = load_pelvis_config()


def obs(hip_y, torso=0.3):
    return WalkObservation(0.889, hip_y, torso, 0.99)


def test_pelvis_rise_sign_and_scale():
    ph = PelvisHeight(CFG)
    n0 = obs(0.62)
    for k in range(60):
        r = ph.update(k / 30, obs(0.62 - 0.06), n0)            # hips 0.06 image heights higher = 0.1 m (torso 0.5 m)
    assert r == pytest.approx(0.06 * CFG.torso_m / 0.3, abs=0.005)
    ph = PelvisHeight(CFG)
    for k in range(60):
        r = ph.update(k / 30, obs(0.62 + 0.06), n0)
    assert r < -0.08


def test_one_euro_quiet_at_rest_fast_on_jumps():
    ph = PelvisHeight(CFG)
    n0 = obs(0.62)
    rng = np.random.default_rng(1)
    k_m = 0.3 / CFG.torso_m                                                  # image heights per metre
    out = [ph.update(k / 30, obs(0.62 - rng.uniform(-0.01, 0.01) * k_m), n0) for k in range(90)]
    assert np.std(out[30:]) < 0.004
    t = 3.0
    for k in range(4):                                                       # 0.2 m jump, held
        r = ph.update(t + k / 30, obs(0.62 - 0.2 * k_m), n0)
    assert r == pytest.approx(0.2, abs=0.05)
