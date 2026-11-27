"""Synthetic MediaPipe poses for held-out retargeting tests.

Written *before* the retargeter, independently of it. Poses are built in the robot convention
(x forward, y left, z up; arm vectors expressed in the chest/torso frame) and converted to
MediaPipe world-landmark axes (x = subject's left, y down, z = backward / away from camera).

Hand convention (shared spec with the retargeter):
  hand direction  = wrist -> midpoint(index, pinky)
  palm normal     = left:  cross(pinky - wrist, index - wrist)
                    right: cross(index - wrist, pinky - wrist)
  i.e. the normal points out of the palm. With the forearm forward and thumb up, palms face medially.
"""
from __future__ import annotations

import numpy as np

# MediaPipe Pose indices
NOSE = 0
L_EYE_IN, L_EYE, L_EYE_OUT, R_EYE_IN, R_EYE, R_EYE_OUT = 1, 2, 3, 4, 5, 6
L_EAR, R_EAR, MOUTH_L, MOUTH_R = 7, 8, 9, 10
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_PINKY, R_PINKY, L_INDEX, R_INDEX, L_THUMB, R_THUMB = 17, 18, 19, 20, 21, 22
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 23, 24, 25, 26, 27, 28
L_HEEL, R_HEEL, L_FOOT, R_FOOT = 29, 30, 31, 32

UPPER_ARM, FOREARM, HAND = 0.28, 0.25, 0.085

# robot (fwd, left, up) -> MediaPipe (x=left, y=down, z=backward)
ROBOT_TO_MP = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def to_mp(points_robot):
    return np.asarray(points_robot) @ ROBOT_TO_MP.T


def palm_side_vector(side, h, n):
    """In-palm vector pointing from pinky toward index (see module docstring)."""
    return np.cross(n, h) if side == "left" else np.cross(h, n)


NEUTRAL_ARM = {  # upper arm down, forearm forward (elbow 90 deg), thumb up, palm medial
    "left": dict(upper=(0, 0, -1), fore=(1, 0, 0), hand=(1, 0, 0), palm=(0, -1, 0)),
    "right": dict(upper=(0, 0, -1), fore=(1, 0, 0), hand=(1, 0, 0), palm=(0, 1, 0)),
}


def make_pose(left=None, right=None, torso_ypr=(0.0, 0.0, 0.0), head_yp=(0.0, 0.0), pelvis_yaw=0.0):
    """Return (33, 3) MediaPipe world landmarks.

    left/right: dict(upper, fore, hand, palm) unit-ish vectors in the *chest* frame.
    torso_ypr: chest rotation relative to pelvis, R = Rz(yaw) Rx(roll) Ry(pitch) (G1 waist order).
    head_yp: head relative to chest, R = Ry(pitch) Rz(yaw) (G1+ neck order).
    """
    arms = {"left": {**NEUTRAL_ARM["left"], **(left or {})}, "right": {**NEUTRAL_ARM["right"], **(right or {})}}
    P = np.zeros((33, 3))
    Rp = rz(pelvis_yaw)
    yaw, roll, pitch = torso_ypr
    Rc = Rp @ rz(yaw) @ rx(roll) @ ry(pitch)

    P[L_HIP] = Rp @ [0, 0.09, 0]
    P[R_HIP] = Rp @ [0, -0.09, 0]
    for hip, knee, ank, heel, foot, sgn in [(L_HIP, L_KNEE, L_ANK, L_HEEL, L_FOOT, 1), (R_HIP, R_KNEE, R_ANK, R_HEEL, R_FOOT, -1)]:
        P[knee] = P[hip] + [0, 0, -0.42]
        P[ank] = P[knee] + [0, 0, -0.42]
        P[heel] = P[ank] + Rp @ [-0.05, 0, -0.05]
        P[foot] = P[ank] + Rp @ [0.15, 0, -0.06]

    for side, sh, el, wr, idx, pky, th, sgn in [("left", L_SH, L_EL, L_WR, L_INDEX, L_PINKY, L_THUMB, 1),
                                                 ("right", R_SH, R_EL, R_WR, R_INDEX, R_PINKY, R_THUMB, -1)]:
        a = arms[side]
        u, f, h = (Rc @ unit(a["upper"]), Rc @ unit(a["fore"]), Rc @ unit(a["hand"]))
        n = Rc @ unit(a["palm"])
        n = unit(n - np.dot(n, h) * h)
        s = palm_side_vector(side, h, n)
        P[sh] = Rc @ [0, sgn * 0.18, 0.50]
        P[el] = P[sh] + UPPER_ARM * u
        P[wr] = P[el] + FOREARM * f
        P[idx] = P[wr] + HAND * h + 0.022 * s
        P[pky] = P[wr] + HAND * h - 0.022 * s
        P[th] = P[wr] + 0.04 * h + 0.03 * s + 0.02 * n

    Rh = Rc @ ry(head_yp[1]) @ rz(head_yp[0])
    c = Rc @ [0, 0, 0.72]
    P[NOSE] = c + Rh @ [0.10, 0, 0]
    P[L_EAR] = c + Rh @ [0, 0.075, 0]
    P[R_EAR] = c + Rh @ [0, -0.075, 0]
    for i, (dx, dy) in zip([L_EYE_IN, L_EYE, L_EYE_OUT, R_EYE_IN, R_EYE, R_EYE_OUT],
                           [(0.085, .015), (0.083, .03), (0.08, .045), (0.085, -.015), (0.083, -.03), (0.08, -.045)]):
        P[i] = c + Rh @ [dx, dy, 0.03]
    P[MOUTH_L] = c + Rh @ [0.09, 0.025, -0.04]
    P[MOUTH_R] = c + Rh @ [0.09, -0.025, -0.04]
    return to_mp(P)


# ---- MediaPipe Hands (21 landmarks) -------------------------------------------------------------
FINGERS = {"thumb": (1, 2, 3, 4), "index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
           "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}


def make_hand(side, hand=(1, 0, 0), palm=None, curl=0.0):
    """(21, 3) MediaPipe-Hands-style landmarks in MediaPipe axes; `curl` 0 = open, 1 = fist (each joint 90 deg)."""
    h = unit(hand)
    n = unit(palm if palm is not None else NEUTRAL_ARM[side]["palm"])
    n = unit(n - np.dot(n, h) * h)
    s = palm_side_vector(side, h, n)  # toward index
    P = np.zeros((21, 3))
    offsets = {"index": 0.03, "middle": 0.01, "ring": -0.01, "pinky": -0.03}
    for name, (mcp, pip, dip, tip) in FINGERS.items():
        if name == "thumb":
            base = 0.025 * h + 0.035 * s
            d0 = unit(h + s)
        else:
            base = 0.09 * h + offsets[name] * s
            d0 = h
        P[mcp] = base
        pts = [P[mcp]]
        ang = curl * np.pi / 2 * (0.6 if name == "thumb" else 1.0)  # per-joint flexion toward palm (+n)
        for k, seg in enumerate((0.04, 0.025, 0.02), start=1):
            d = np.cos(k * ang) * d0 + np.sin(k * ang) * n  # flexion angles accumulate in the (d0, n) plane
            pts.append(pts[-1] + seg * unit(d))
        P[pip], P[dip], P[tip] = pts[1], pts[2], pts[3]
    return to_mp(P)
