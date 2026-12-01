"""Live reference frames from the camera path (numpy): retargeted G1+ joint angles -> the stock-G1 policy joints (the
neck is split off: moved kinematically, never by the policy), and the root signals from the foot-lock base estimate in
the motion bank's convention (stage2/bank_build.root_signals)."""
from __future__ import annotations

import numpy as np

from .obs_layout import NECK_JOINTS, STOCK_G1_JOINTS


def split_g1plus(joints: dict, default_pose, lo, hi):
    d = np.asarray(default_pose, float)
    q = np.array([float(joints.get(n, d[i])) for i, n in enumerate(STOCK_G1_JOINTS)])
    q = np.clip(q, lo, hi)
    neck = {n: float(joints[n]) for n in NECK_JOINTS if n in joints}
    return q, neck


def body_velocity(xy0, xy1, yaw0, yaw1, z0, z1, z_first, dt):
    vw = (np.asarray(xy1, float) - np.asarray(xy0, float)) / dt
    c, s = np.cos(yaw1), np.sin(yaw1)
    v = np.array([c * vw[0] + s * vw[1], -s * vw[0] + c * vw[1], (z1 - z0) / dt])
    dyaw = float(np.arctan2(np.sin(yaw1 - yaw0), np.cos(yaw1 - yaw0)))
    return v, float(z1 - z_first), dyaw / dt
