"""Clip <-> trajectory points (plain Python; the nodes turn these into trajectory_msgs)."""
from __future__ import annotations

import numpy as np


def clip_to_points(clip):
    return list(clip.joint_names), [(list(map(float, q)), float(t)) for q, t in zip(clip.positions, clip.times)]


def points_to_clip(joint_names, points):
    from humanoid_brain.motion import Clip
    return Clip(list(joint_names), np.array([t for _, t in points]), np.array([q for q, _ in points]))


def sec_to_duration(t: float):
    sec = int(t)
    return sec, int(round((t - sec) * 1e9))
