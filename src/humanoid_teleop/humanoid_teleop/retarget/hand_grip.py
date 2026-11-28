"""Hand open/close (0 = open .. 1 = fist) from 21 MediaPipe Hands landmarks (pure Python + numpy). Flag camera_hand_grip.

Grip = mean over index / middle / ring / pinky of the summed flexion at MCP, PIP and DIP (the angles between
consecutive bones wrist->MCP->PIP->DIP->TIP), mapped linearly from open_deg (-> 0) to fist_deg (-> 1) and clipped.
Angles only: the same value for metric world landmarks and for image landmarks in pixels, at any scale or hand
orientation. The thumb is ignored (its flexion is small and the noisiest).

HandGripFilter smooths each side with a first-order low-pass on the sample time and HOLDS the last value while that
hand is not visible. Sides are keyed by the subject's anatomical side as HumanPose sends them; never swapped here.

G1+ (g1_pl) has fixed rubber hands: find_hand_joints() finds no finger joints, so the grip is published only
(/humanoid/teleop/hand_grip) and drives no robot joint. A jointed hand (e.g. Dex3-1 in the upstream
g1_29dof_with_hand URDF, 7 joints per hand) would need its own mapping and the safety filter.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .landmarks import HAND_FINGERS, HAND_WRIST

_CURLING = ("index", "middle", "ring", "pinky")


@dataclass(frozen=True)
class HandGripConfig:
    open_deg: float = 20.0      # summed MCP+PIP+DIP flexion of a relaxed open hand
    fist_deg: float = 240.0     # ... of a closed fist (human ~ 90 + 100 + 70)
    tau_s: float = 0.12         # low-pass time constant


@dataclass(frozen=True)
class GripState:
    value: float | None         # 0 open .. 1 fist; None = never seen
    held: bool                  # True: hand not visible in this frame, value is the last one


def _angle(a, b):
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.acos(max(-1.0, min(1.0, c)))


def finger_flexion_deg(hand) -> dict | None:
    """Per finger: summed flexion at MCP, PIP, DIP in degrees (None on bad input)."""
    if hand is None:
        return None
    h = np.asarray(hand, float)
    if h.shape != (21, 3) or not np.all(np.isfinite(h)):
        return None
    out = {}
    for name in _CURLING:
        pts = [h[HAND_WRIST]] + [h[i] for i in HAND_FINGERS[name]]
        bones = [pts[k + 1] - pts[k] for k in range(4)]
        if any(np.linalg.norm(b) < 1e-9 for b in bones):
            return None
        out[name] = math.degrees(sum(_angle(bones[k], bones[k + 1]) for k in range(3)))
    return out


def grip_from_landmarks(hand, cfg: HandGripConfig = HandGripConfig()) -> float | None:
    f = finger_flexion_deg(hand)
    if f is None:
        return None
    s = float(np.mean(list(f.values())))
    return float(min(1.0, max(0.0, (s - cfg.open_deg) / (cfg.fist_deg - cfg.open_deg))))


class HandGripFilter:
    def __init__(self, cfg: HandGripConfig = HandGripConfig()):
        self.cfg = cfg
        self._v = {"left": None, "right": None}
        self._t = {"left": None, "right": None}

    def update(self, t: float, hands: dict | None) -> dict:
        hands = hands or {}
        out = {}
        for side in ("left", "right"):
            g = grip_from_landmarks(hands.get(side), self.cfg)
            if g is None:
                out[side] = GripState(self._v[side], True)
                continue
            if self._v[side] is None or self._t[side] is None:
                self._v[side] = g
            else:
                dt = max(0.0, t - self._t[side])
                a = 1.0 - math.exp(-dt / self.cfg.tau_s)
                self._v[side] += a * (g - self._v[side])
            self._t[side] = t
            out[side] = GripState(self._v[side], False)
        return out


def find_hand_joints(urdf_path) -> dict:
    """Movable joints named '<side>_hand_*' (finger joints). G1+ -> none."""
    from humanoid_common.kinematics import URDFModel
    m = URDFModel(Path(urdf_path))
    out = {"left": [], "right": []}
    for name, j in m.joints.items():
        for side in out:
            if name.startswith(f"{side}_hand_") and j.movable:
                out[side].append(name)
    return out
