"""Held-out tests (committed before the code): copy the operator's hip sway + torso lean onto the G1+ waist
(flag camera_hip_sway). KINEMATIC display on a fixed / kinematic pelvis: the robot's TORSO shows the motion.

Spec (humanoid_teleop.retarget.sway, pure Python):
  operator_angles(pose_world_mp (33, 3), visibility=None, min_visibility=0.5) -> (yaw, roll, pitch) | None, robot axes:
    yaw   = hip line yaw, + = operator turned to THEIR left (CCW from above)
    roll  = hip line roll, + = operator's LEFT hip higher than the right
    pitch = trunk lean (hip midpoint -> shoulder midpoint), + = forward (toward the camera)
    None if hips / shoulders are missing, non-finite or below min_visibility.
  load_sway_config(path=None) -> SwayConfig (src/humanoid_teleop/config/sway.yaml: calib_s, calib_max_spread_rad,
    deadband_rad, tau_s, min_visibility; fails closed).
  SwayFollower(cfg).update(t, pose, visibility) -> SwayState(waist: {waist_yaw_joint, waist_roll_joint,
    waist_pitch_joint} | None, state: calibrating | active | held)
    * neutral = median over calib_s of still frames (removes camera tilt / standing bias); waist None meanwhile;
    * waist_yaw = yaw - yaw0, waist_roll = roll - roll0, waist_pitch = pitch - pitch0 (rad), each with a deadband
      (|d| <= deadband -> exactly 0, continuous beyond) and a first-order low-pass (tau_s);
    * no usable pose -> HOLD the last waist values (state held), indefinitely; never seen -> None;
    * NOT clamped here: the safety node clamps (safety.yaml joint_limit_overrides for the 3 waist joints, tighter
      than the URDF +-0.52 roll/pitch, +-2.62 yaw) and stop wins there (stream gate).
  Directions are judged on the ROBOT with URDF FK (pelvis frame), so no sign convention is assumed:
    operator turns left -> robot torso faces left; operator leans forward -> robot torso top moves forward;
    operator's left hip up -> robot's LEFT shoulder up (left = robot's left, no mirror).
"""
from __future__ import annotations

import numpy as np
import pytest

import synthetic_poses as sp
from humanoid_common.flags import DEFAULT_PATH, load_flags
from humanoid_common.kinematics import URDFModel
from humanoid_common.paths import G1PL_URDF
from humanoid_safety.stream_gate import StreamGate
from humanoid_safety.trajectory_filter import UPPER_BODY_JOINTS, SafetyFilter
from humanoid_teleop.retarget.sway import SwayFollower, load_sway_config, operator_angles

WAIST = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
MODEL = URDFModel(G1PL_URDF)
TORSO = MODEL.chain("pelvis", "torso_link")
SH = {s: MODEL.chain("pelvis", f"{s}_shoulder_pitch_link") for s in ("left", "right")}
FPS = 30.0


def rolled(pose_mp, roll):
    """Whole operator rotated about the forward axis by `roll` (robot frame Rx): + lifts their left side."""
    P = np.asarray(pose_mp) @ np.linalg.inv(sp.ROBOT_TO_MP).T          # MP -> robot axes
    return (P @ sp.rx(roll).T) @ sp.ROBOT_TO_MP.T


def robot_torso(waist):
    q = np.array([waist[n] for n in TORSO.joint_names])
    T = TORSO.fk(q).tip
    sh = {s: SH[s].fk(np.array([waist.get(n, 0.0) for n in SH[s].joint_names])).joint_origin(f"{s}_shoulder_pitch_joint")
          for s in SH}
    return T[:3, 0], T[:3, 2], sh                                        # torso x axis, z axis, shoulder points


def follow(pose, secs_neutral=None, secs=2.0, cfg=None, neutral=None):
    cfg = cfg or load_sway_config()
    f = SwayFollower(cfg)
    t = 0.0
    neutral = sp.make_pose() if neutral is None else neutral
    for _ in range(int(((secs_neutral or cfg.calib_s) + 0.5) * FPS)):
        out = f.update(t, neutral, np.ones(33))
        t += 1 / FPS
    assert out.state == "active"
    for _ in range(int(secs * FPS)):
        out = f.update(t, pose, np.ones(33))
        t += 1 / FPS
    return f, out, t


# ---------------------------------------------------------------- operator angles
def test_operator_angles_signs():
    assert operator_angles(sp.make_pose()) == pytest.approx((0, 0, 0), abs=1e-6)
    assert operator_angles(sp.make_pose(pelvis_yaw=0.3))[0] == pytest.approx(0.3, abs=0.02)
    assert operator_angles(rolled(sp.make_pose(), 0.2))[1] == pytest.approx(0.2, abs=0.02)
    assert operator_angles(sp.make_pose(torso_ypr=(0, 0, 0.3)))[2] > 0.1


def test_operator_angles_missing():
    vis = np.ones(33)
    vis[23] = 0.1
    assert operator_angles(sp.make_pose(), vis) is None
    p = sp.make_pose()
    p[12, 0] = np.nan
    assert operator_angles(p) is None
    assert operator_angles(None) is None


# ---------------------------------------------------------------- directions on the robot (FK)
def test_turn_left_robot_torso_faces_left():
    _, out, _ = follow(sp.make_pose(pelvis_yaw=0.4))
    x, _, _ = robot_torso(out.waist)
    assert x[1] > 0.2


def test_lean_forward_robot_torso_forward():
    _, out, _ = follow(sp.make_pose(torso_ypr=(0, 0, 0.3)))
    _, z, _ = robot_torso(out.waist)
    assert z[0] > 0.1


@pytest.mark.parametrize("roll,up", [(0.2, "left"), (-0.2, "right")])
def test_hip_roll_lifts_the_same_side(roll, up):
    _, out, _ = follow(rolled(sp.make_pose(), roll))
    _, _, sh = robot_torso(out.waist)
    other = "right" if up == "left" else "left"
    assert sh[up][2] - sh[other][2] > 0.03


# ---------------------------------------------------------------- calibration / filter / hold
def test_calibration_removes_bias():
    biased = rolled(sp.make_pose(torso_ypr=(0, 0, 0.1)), 0.05)
    _, out, _ = follow(biased, neutral=biased)
    assert out.waist == {n: 0.0 for n in WAIST}


def test_none_until_calibrated():
    f = SwayFollower(load_sway_config())
    out = f.update(0.0, sp.make_pose(), np.ones(33))
    assert out.state == "calibrating" and out.waist is None


def test_deadband_is_exact_zero():
    cfg = load_sway_config()
    _, out, _ = follow(sp.make_pose(pelvis_yaw=cfg.deadband_rad * 0.6), cfg=cfg)
    assert out.waist["waist_yaw_joint"] == 0.0


def test_smoothing_not_instant():
    cfg = load_sway_config()
    f, _, t = follow(sp.make_pose(), secs=0.5, cfg=cfg)
    first = f.update(t, sp.make_pose(pelvis_yaw=0.5), np.ones(33))
    assert 0 <= first.waist["waist_yaw_joint"] < 0.25


def test_pose_loss_holds_indefinitely():
    f, out, t = follow(sp.make_pose(pelvis_yaw=0.4))
    last = dict(out.waist)
    h = f.update(t, None, None)
    assert h.state == "held" and h.waist == last
    vis = np.zeros(33)
    h = f.update(t + 10.0, sp.make_pose(), vis)
    assert h.state == "held" and h.waist == last


# ---------------------------------------------------------------- safety: clamps from safety.yaml, stop wins
def test_waist_limits_tightened_in_safety_yaml():
    import yaml
    from humanoid_safety.config import DEFAULT_SAFETY_CONFIG
    ov = yaml.safe_load(open(DEFAULT_SAFETY_CONFIG))["joint_limit_overrides"]
    sf = SafetyFilter()
    for n in WAIST:
        assert n in ov
        lo, hi = sf.limits[n]
        assert (lo, hi) == pytest.approx(tuple(ov[n]))
        j = MODEL.joints[n]
        assert lo > j.lower and hi < j.upper


def test_stream_gate_clamps_a_huge_lean():
    sf = SafetyFilter()
    gate = StreamGate(sf, 50.0, 0.3)
    cur = dict.fromkeys(UPPER_BODY_JOINTS, 0.0)
    target = {**cur, "waist_yaw_joint": 2.5, "waist_roll_joint": -0.5, "waist_pitch_joint": 0.5}
    t = 0.0
    for _ in range(500):
        out = gate.step(target, t, t, cur)
        cur = out.command
        t += 0.02
    for n in WAIST:
        lo, hi = sf.limits[n]
        assert lo - 1e-9 <= cur[n] <= hi + 1e-9


def test_flags_exist_and_are_off():
    f = load_flags(DEFAULT_PATH)
    assert f.get("camera_hip_sway") is False and f.get("walk_leg_animation") is False
