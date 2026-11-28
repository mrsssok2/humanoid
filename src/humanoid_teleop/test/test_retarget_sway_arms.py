"""Held-out (committed before the fix): with hip sway on, the arms are retargeted through the SWAYED robot torso.

Gazebo legs/sway check (mock, 2026-11-28): operator's whole body rolled 0.2 rad -> the arms were computed relative to
the operator's current pelvis while the sway set the waist separately -> right forearm into the torso -> the stream
gate held the whole command (waist stuck at 0.08 rad).
Spec: Retargeter.retarget(..., waist={waist joints} | None, pelvis=3x3 | None). With waist given, those (clipped)
values are the waist output and define the torso; with pelvis given, it replaces the operator's pelvis frame (the
teleop node passes the frame captured when the sway neutral was set). Defaults: behaviour unchanged.
Then the robot's forearm directions in its pelvis frame equal the operator's forearm directions (robot axes)
within 10 deg, and the pose is collision-free, for whole-body roll / yaw.
"""
from __future__ import annotations

import numpy as np
import pytest

import synthetic_poses as sp
from humanoid_common.kinematics import URDFModel
from humanoid_common.paths import G1PL_URDF
from humanoid_safety.trajectory_filter import SafetyFilter
from humanoid_teleop.retarget import RetargetConfig, Retargeter
from humanoid_teleop.retarget.landmarks import mp_to_robot
from humanoid_teleop.retarget.sway import SwayFollower, load_sway_config

M = URDFModel(G1PL_URDF)
CH = {s: M.chain("pelvis", f"{s}_wrist_roll_link") for s in ("left", "right")}
IDX = {"left": (13, 15), "right": (14, 16)}            # elbow, wrist


def rolled(p, r):
    P = np.asarray(p) @ np.linalg.inv(sp.ROBOT_TO_MP).T
    return (P @ sp.rx(r).T) @ sp.ROBOT_TO_MP.T


def robot_forearm(q, side):
    ch = CH[side]
    fr = ch.fk(np.array([q.get(n, 0.0) for n in ch.joint_names]))
    v = fr.joint_origin(f"{side}_wrist_roll_joint") - fr.joint_origin(f"{side}_elbow_joint")
    return v / np.linalg.norm(v)


def deg(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1, 1))))


@pytest.mark.parametrize("pose", [rolled(sp.make_pose(), 0.2), rolled(sp.make_pose(), -0.2), sp.make_pose(pelvis_yaw=0.4)])
def test_arms_follow_world_direction_through_swayed_torso(pose):
    rt = Retargeter(RetargetConfig(str(G1PL_URDF), smoothing=False, use_torso=False))
    sw = SwayFollower(load_sway_config())
    neutral = sp.make_pose()
    t = 0.0
    for _ in range(60):
        rt.retarget(neutral, visibility=np.ones(33), t=t)
        sw.update(t, neutral, np.ones(33))
        t += 1 / 30
    R0 = rt._R_pelvis.copy()
    for _ in range(60):
        w = sw.update(t, pose, np.ones(33)).waist
        res = rt.retarget(pose, visibility=np.ones(33), t=t, waist=w, pelvis=R0)
        t += 1 / 30
    q = dict(res.joints)
    for n, v in w.items():
        assert q[n] == pytest.approx(v)
    P = mp_to_robot(pose)
    for side, (e, wr) in IDX.items():
        human = (P[wr] - P[e]) / np.linalg.norm(P[wr] - P[e])
        assert deg(robot_forearm(q, side), human) < 10.0, side
    assert SafetyFilter().min_clearance(q)[0] >= 0


def test_defaults_unchanged():
    a = Retargeter(RetargetConfig(str(G1PL_URDF), smoothing=False))
    b = Retargeter(RetargetConfig(str(G1PL_URDF), smoothing=False))
    p = sp.make_pose(pelvis_yaw=0.2)
    assert a.retarget(p, visibility=np.ones(33)).joints == b.retarget(p, visibility=np.ones(33), waist=None, pelvis=None).joints
