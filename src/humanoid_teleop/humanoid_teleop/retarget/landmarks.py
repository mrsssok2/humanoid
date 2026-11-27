"""MediaPipe landmark indices and the single place where MediaPipe axes are converted.

MediaPipe Pose *world* landmarks: metres, origin between the hips, x = subject's left
(image right for a non-mirrored camera), y = down, z = away from the camera (negative is
toward it). We convert to REP-103 robot axes: x forward (toward the camera), y left, z up.
"""
from __future__ import annotations

import numpy as np

NOSE = 0
L_EYE, R_EYE = 2, 5
L_EAR, R_EAR = 7, 8
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_PINKY, R_PINKY = 17, 18
L_INDEX, R_INDEX = 19, 20
L_THUMB, R_THUMB = 21, 22
L_HIP, R_HIP = 23, 24
NUM_POSE = 33

ARM = {  # side -> (shoulder, elbow, wrist, index, pinky)
    "left": (L_SHOULDER, L_ELBOW, L_WRIST, L_INDEX, L_PINKY),
    "right": (R_SHOULDER, R_ELBOW, R_WRIST, R_INDEX, R_PINKY),
}

# MediaPipe Hands (21 landmarks)
HAND_WRIST = 0
HAND_FINGERS = {"thumb": (1, 2, 3, 4), "index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
                "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}

MP_TO_ROBOT = np.array([[0.0, 0.0, -1.0],   # forward = -z_mp
                        [1.0, 0.0, 0.0],    # left    = +x_mp
                        [0.0, -1.0, 0.0]])  # up      = -y_mp

# left/right swap permutation of the 33 pose landmarks (for mirror mode)
_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20),
          (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
MIRROR_PERM = np.arange(NUM_POSE)
for a, b in _PAIRS:
    MIRROR_PERM[a], MIRROR_PERM[b] = b, a


def mp_to_robot(points: np.ndarray) -> np.ndarray:
    return np.asarray(points, float) @ MP_TO_ROBOT.T


def mirror_pose(points_robot: np.ndarray, visibility: np.ndarray | None = None):
    """Reflect across the sagittal plane (y -> -y) and swap left/right landmarks."""
    p = points_robot[MIRROR_PERM] * np.array([1.0, -1.0, 1.0])
    v = None if visibility is None else np.asarray(visibility)[MIRROR_PERM]
    return p, v
