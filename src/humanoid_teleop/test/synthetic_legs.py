"""Synthetic operator legs for held-out leg-retargeting tests, built from the ROBOT's own FK (independent of the
retargeter's formulas): pick G1+ leg joint angles, place MediaPipe hip / knee / ankle / heel / foot-index landmarks
where the robot's leg would put them (pelvis frame = camera-aligned robot axes), convert to MediaPipe axes.
Ankle roll is always 0 (the retargeter cannot see it from one heel->toe vector)."""
from __future__ import annotations

import numpy as np

import synthetic_poses as sp
from humanoid_common.joints import LEG_JOINTS
from humanoid_common.kinematics import URDFModel
from humanoid_common.paths import G1PL_URDF

M = URDFModel(G1PL_URDF)
CH = {s: M.chain("pelvis", f"{s}_ankle_roll_link") for s in ("left", "right")}
IDX = {"left": dict(hip=23, knee=25, ankle=27, heel=29, foot=31), "right": dict(hip=24, knee=26, ankle=28, heel=30, foot=32)}


def leg_points(q, side):
    """Robot-axes points (pelvis frame) of one leg for joint dict q (missing joints = 0)."""
    ch = CH[side]
    fr = ch.fk(np.array([q.get(n, 0.0) for n in ch.joint_names]))
    R = fr.tip[:3, :3]
    ankle = fr.joint_origin(f"{side}_ankle_pitch_joint")
    return dict(hip=fr.joint_origin(f"{side}_hip_roll_joint"), knee=fr.joint_origin(f"{side}_knee_joint"), ankle=ankle,
                heel=ankle + R @ [-0.05, 0.0, -0.035], foot=ankle + R @ [0.15, 0.0, -0.035])


def make_pose_legs(q=None, base=None):
    """(33, 3) MediaPipe world landmarks: upper body from synthetic_poses.make_pose(), legs from robot FK at q.
    The landmark origin is moved to the hip midpoint (as MediaPipe does)."""
    q = q or {}
    base = sp.make_pose() if base is None else base
    P = np.asarray(base) @ np.linalg.inv(sp.ROBOT_TO_MP).T            # robot axes
    pts = {s: leg_points(q, s) for s in ("left", "right")}
    mid = (pts["left"]["hip"] + pts["right"]["hip"]) / 2
    for s in ("left", "right"):
        for k, i in IDX[s].items():
            P[i] = pts[s][k] - mid
    return P @ sp.ROBOT_TO_MP.T


def legs_q(**kw):
    q = dict.fromkeys(LEG_JOINTS, 0.0)
    q.update({f"{k}_joint": v for k, v in kw.items()})
    return q


_WARM = {}


def ankle_ik(side, target, knee0=0.3):
    """Robot leg joints putting the ankle point at `target` (pelvis frame, from leg_points) with the sole level:
    solve hip pitch, hip roll, knee (ankle pitch = -(hip pitch + knee), ankle roll = -hip roll). Test helper.
    Several starts (previous solution, then knee 0.3 / 1.0 / 1.8 rad); per start Newton then damped least squares;
    only human-like solutions (knee 0..2.88 rad forward, |hip pitch| < 2.5, |hip roll| < 1) are accepted."""
    target = np.asarray(target, float)

    def f(x):
        q = {f"{side}_hip_pitch_joint": x[0], f"{side}_hip_roll_joint": x[1], f"{side}_knee_joint": x[2],
             f"{side}_ankle_pitch_joint": -(x[0] + x[2]), f"{side}_ankle_roll_joint": -x[1]}
        return q, leg_points(q, side)["ankle"]

    def solve(x):
        for it in range(120):
            q, a = f(x)
            r = a - target
            if np.linalg.norm(r) < 1e-10:
                return x
            J = np.empty((3, 3))
            for k in range(3):
                d = np.zeros(3)
                d[k] = 1e-7
                J[:, k] = (f(x + d)[1] - a) / 1e-7
            lam = 0.0 if it < 40 else 1e-4
            x = x + np.linalg.solve(J.T @ J + (lam + 1e-12) * np.eye(3), -J.T @ r)
            x[2] = abs(x[2])
        return x

    starts = ([_WARM[side]] if side in _WARM else []) + [np.array([-k / 2, 0.0, k]) for k in (knee0, 1.0, 1.8)]
    for x0 in starts:
        x = solve(np.array(x0, float))
        q, a = f(x)
        if np.linalg.norm(a - target) < 1e-6 and 0.0 <= x[2] <= 2.88 and abs(x[0]) < 2.5 and abs(x[1]) < 1.0:
            _WARM[side] = x.copy()
            return q
    raise AssertionError(("unreachable", side, target))


def legs_for(pelvis_xyz, yaw, feet_world):
    """Leg joints for a pelvis at pelvis_xyz with heading yaw whose ankles are at feet_world {side: xyz} (world)."""
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    q = {}
    for side, w in feet_world.items():
        q.update(ankle_ik(side, R.T @ (np.asarray(w, float) - np.asarray(pelvis_xyz, float))))
    return q, R
