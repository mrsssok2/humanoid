"""Full-body emulator v2: operator pelvis orientation + pelvis height (pure Python). Flag camera_full_body. KINEMATIC.

operator_pelvis_frame keeps the hip-line TILT (the camera-mode retargeter levels it because the robot pelvis stayed
upright there). The robot base copies its yaw and roll (relative to the neutral); pitch is not observable from the hips
(0). The waist is the chest relative to this pelvis (Retargeter use_torso with pelvis=), so hips shaken under a still
chest rotate the base and counter-rotate the waist, and the robot's torso stays still like the operator's.
PelvisHeight: pelvis rise from the image anchor (pinhole: -(hip_y - hip_y0) * torso_m / torso_len), One-Euro filtered
(quiet at rest, little lag on fast moves such as jumps).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import yaml

from .landmarks import L_HIP, R_HIP
from .one_euro import OneEuroFilter


def _default_path() -> Path:
    src = Path(__file__).resolve().parents[2] / "config/pelvis.yaml"
    if src.exists():
        return src
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory("humanoid_teleop")) / "config/pelvis.yaml"
    except Exception:  # noqa: BLE001
        return src


DEFAULT_PELVIS_CONFIG = _default_path()


@dataclass(frozen=True)
class PelvisConfig:
    torso_m: float
    min_cutoff_hz: float
    beta: float
    d_cutoff_hz: float


def load_pelvis_config(path=None) -> PelvisConfig:
    path = Path(path or DEFAULT_PELVIS_CONFIG)
    d = yaml.safe_load(path.read_text()) or {}
    names = [f.name for f in fields(PelvisConfig)]
    if not isinstance(d, dict) or set(d) != set(names):
        raise ValueError(f"{path}: keys must be exactly {names}")
    vals = {}
    for k in names:
        v = float(d[k])
        if not math.isfinite(v) or v <= 0:
            raise ValueError(f"{k} must be finite and > 0")
        vals[k] = v
    return PelvisConfig(**vals)


def operator_pelvis_frame(P_robot):
    P = np.asarray(P_robot, float)
    y = P[L_HIP] - P[R_HIP]
    if not np.all(np.isfinite(y)) or np.linalg.norm(y) < 1e-6:
        return None
    y = y / np.linalg.norm(y)
    up = np.array([0.0, 0.0, 1.0])
    z = up - np.dot(up, y) * y
    z /= np.linalg.norm(z)
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def pelvis_yaw_roll(R):
    """R = Rz(yaw) Rx(roll) (pitch 0 by construction)."""
    R = np.asarray(R, float)
    return math.atan2(R[1, 0], R[0, 0]), math.atan2(R[2, 1], R[2, 2])


def rot_yaw_roll(yaw, roll):
    cy, sy, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(roll), math.sin(roll)
    return np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])


class PelvisHeight:
    def __init__(self, cfg: PelvisConfig):
        self.cfg = cfg
        self.f = OneEuroFilter(cfg.min_cutoff_hz, cfg.beta, cfg.d_cutoff_hz)
        self.value = 0.0

    def update(self, t, obs, neutral):
        if obs is None or neutral is None or not (obs.torso_len > 0 and math.isfinite(obs.hip_y)):
            return self.value
        raw = -(obs.hip_y - neutral.hip_y) * self.cfg.torso_m / obs.torso_len
        self.value = float(self.f(raw, t))
        return self.value
