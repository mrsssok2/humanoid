"""Frame intake before retargeting (pure Python): never let a flipped frame swap the robot's arms.

HMN1 / HumanPose carry `mirrored`: the sender flipped the image BEFORE inference, so MediaPipe reported the
mirror person (x reflected, every left/right label swapped). windows/body_cam.py never does this, but the
protocol allows it (the prosthetic-hand app flips first).
  default (flag camera_unflip_mirrored_frames off): drop such frames -> None
  flag on: undo the flip (negate x, swap left/right pose landmarks and the two hands) and continue.
The user-facing mirror behaviour is a separate, later step: RetargetConfig.mirror (flag camera_mirror).
"""
from __future__ import annotations

import numpy as np

from .retarget.landmarks import MIRROR_PERM

_FLIP_X = np.array([-1.0, 1.0, 1.0])


def unflip(pose_world, visibility=None, hands=None):
    pose = np.asarray(pose_world, float)[MIRROR_PERM] * _FLIP_X
    vis = None if visibility is None else np.asarray(visibility, float)[MIRROR_PERM]
    out_h = None
    if hands is not None:
        f = lambda h: None if h is None else np.asarray(h, float) * _FLIP_X  # noqa: E731
        out_h = {"left": f(hands.get("right")), "right": f(hands.get("left"))}
    return pose, vis, out_h


def prepare_pose(pose_world, visibility, hands, mirrored: bool, unflip_mirrored: bool = False):
    if not mirrored:
        return pose_world, visibility, hands
    if not unflip_mirrored:
        return None
    return unflip(pose_world, visibility, hands)
