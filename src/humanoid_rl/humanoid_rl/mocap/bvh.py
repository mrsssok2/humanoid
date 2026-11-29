"""Minimal BVH reader + forward kinematics (CMU cgspeed conversion, Ubisoft LAFAN1). numpy only; no data here.

Rotation channels compose in the listed order (R = R_c1 @ R_c2 @ R_c3, intrinsic). Positions are in BVH units
and BVH axes (Y up for both CMU and LAFAN1); conversion to the robot frame happens in retarget_clip.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Skeleton:
    names: list            # joints in file order; End Sites are '<parent>_end' with no channels
    parents: list          # index of the parent, -1 for the root
    offsets: np.ndarray    # (J, 3)
    channels: list         # per joint: list of channel names
    frames: np.ndarray     # (T, total channels)
    frame_time: float


def _rot(axis: str, deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "X":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "Y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def parse(text: str) -> Skeleton:
    tok = text.split()
    i = 0
    names, parents, offsets, channels, stack = [], [], [], [], []
    while tok[i] != "MOTION":
        t = tok[i]
        if t in ("ROOT", "JOINT"):
            names.append(tok[i + 1])
            parents.append(stack[-1] if stack else -1)
            channels.append([])
            offsets.append(None)
            i += 2
        elif t == "End":
            names.append(names[stack[-1]] + "_end")
            parents.append(stack[-1])
            channels.append([])
            offsets.append(None)
            i += 2
        elif t == "{":
            stack.append(len(names) - 1)
            i += 1
        elif t == "}":
            stack.pop()
            i += 1
        elif t == "OFFSET":
            offsets[stack[-1]] = [float(x) for x in tok[i + 1:i + 4]]
            i += 4
        elif t == "CHANNELS":
            n = int(tok[i + 1])
            channels[stack[-1]] = tok[i + 2:i + 2 + n]
            i += 2 + n
        else:
            i += 1                                      # HIERARCHY etc.
    n_frames = int(tok[tok.index("Frames:", i) + 1])
    j = tok.index("Time:", i)
    frame_time = float(tok[j + 1])
    n_ch = sum(len(c) for c in channels)
    vals = np.array(tok[j + 2:j + 2 + n_frames * n_ch], float).reshape(n_frames, n_ch)
    return Skeleton(names, parents, np.array(offsets, float), channels, vals, frame_time)


def fk(s: Skeleton) -> np.ndarray:
    """(T, J, 3) global joint positions."""
    T, J = s.frames.shape[0], len(s.names)
    P = np.zeros((T, J, 3))
    R = np.zeros((T, J, 3, 3))
    col = 0
    cols = []
    for ch in s.channels:
        cols.append(col)
        col += len(ch)
    for t in range(T):
        f = s.frames[t]
        for j in range(J):
            pos = s.offsets[j].copy()
            rot = np.eye(3)
            for k, c in enumerate(s.channels[j]):
                v = f[cols[j] + k]
                if c.endswith("position"):
                    pos[{"X": 0, "Y": 1, "Z": 2}[c[0]]] += v
                else:
                    rot = rot @ _rot(c[0], v)
            p = s.parents[j]
            if p < 0:
                P[t, j], R[t, j] = pos, rot
            else:
                P[t, j] = P[t, p] + R[t, p] @ pos
                R[t, j] = R[t, p] @ rot
    return P
