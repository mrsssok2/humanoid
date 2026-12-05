"""Joint-angle stick figure for the dashboard (pure numpy): URDF FK of the G1+, front view (y left, z up), metres.
Shown when no camera / Gazebo image is available. Base is drawn fixed at the origin (no base pose)."""
from __future__ import annotations

import numpy as np

CHAINS = (("pelvis", "torso_link"), ("torso_link", "head_link"),
          ("torso_link", "left_wrist_yaw_link"), ("torso_link", "right_wrist_yaw_link"),
          ("pelvis", "left_ankle_roll_link"), ("pelvis", "right_ankle_roll_link"))
_CACHE: dict = {}


def _chain(model, root, tip):
    key = (id(model), root, tip)
    if key not in _CACHE:
        _CACHE[key] = model.chain(root, tip)
    return _CACHE[key]


def stick_figure(model, q: dict) -> list:
    lines = []
    for root, tip in CHAINS:
        if not (model.has_link(root) and model.has_link(tip)):
            continue
        if root != "pelvis":                      # the root moves with its own joints (e.g. the waist)
            pre = _chain(model, "pelvis", root)
            T0 = pre.fk(np.array([q.get(n, 0.0) for n in pre.joint_names])).tip
        else:
            T0 = np.eye(4)
        ch = _chain(model, root, tip)
        fr = ch.fk(np.array([q.get(n, 0.0) for n in ch.joint_names]))
        pts = [T0[:3, 3]] + [(T0 @ np.r_[o, 1.0])[:3] for o in fr.origins.values()] + [(T0 @ fr.tip)[:3, 3]]
        lines.append([[round(float(p[1]), 4), round(float(p[2]), 4)] for p in pts])
    return lines
