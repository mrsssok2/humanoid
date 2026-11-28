"""Operator hip sway + torso lean -> G1+ waist yaw / roll / pitch (pure Python). Flag camera_hip_sway.

The robot's pelvis is fixed (or set kinematically), so the TORSO shows the operator's pelvis motion:
  waist_yaw   <- hip line yaw   (+ = operator turned to their left)
  waist_roll  <- hip line roll  (+ = operator's left hip higher; robot: left shoulder up)
  waist_pitch <- trunk lean, hip midpoint -> shoulder midpoint (+ = forward)
each relative to a neutral calibrated while standing still (camera tilt cancels), with a deadband and a first-order
low-pass. No usable pose -> hold the last values. Not clamped here: the safety node clamps (safety.yaml
joint_limit_overrides) and stop wins there. When on, it replaces the retargeter's waist (camera_use_torso).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import yaml

from .landmarks import L_HIP, L_SHOULDER, R_HIP, R_SHOULDER, mp_to_robot

WAIST = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")


def _default_path() -> Path:
    src = Path(__file__).resolve().parents[2] / "config/sway.yaml"
    if src.exists():
        return src
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory("humanoid_teleop")) / "config/sway.yaml"
    except Exception:  # noqa: BLE001
        return src


DEFAULT_SWAY_CONFIG = _default_path()


@dataclass(frozen=True)
class SwayConfig:
    calib_s: float
    calib_max_spread_rad: float
    deadband_rad: float
    tau_s: float
    min_visibility: float


def load_sway_config(path=None) -> SwayConfig:
    path = Path(path or DEFAULT_SWAY_CONFIG)
    d = yaml.safe_load(path.read_text()) or {}
    names = [f.name for f in fields(SwayConfig)]
    if not isinstance(d, dict) or set(d) != set(names):
        raise ValueError(f"{path}: keys must be exactly {names}")
    vals = {}
    for k in names:
        try:
            v = float(d[k])
        except (TypeError, ValueError):
            raise ValueError(f"{k}: bad value {d[k]!r}") from None
        if not math.isfinite(v) or v <= 0:
            raise ValueError(f"{k} must be finite and > 0")
        vals[k] = v
    if vals["min_visibility"] >= 1:
        raise ValueError("min_visibility must be < 1")
    return SwayConfig(**vals)


def operator_angles(pose_world_mp, visibility=None, min_visibility: float = 0.5):
    if pose_world_mp is None:
        return None
    p = np.asarray(pose_world_mp, float)
    idx = [L_HIP, R_HIP, L_SHOULDER, R_SHOULDER]
    if p.ndim != 2 or p.shape[0] < 33 or not np.all(np.isfinite(p[idx])):
        return None
    if visibility is not None:
        v = np.asarray(visibility, float)
        if v.shape[0] < 33 or not np.all(np.isfinite(v[idx])) or v[idx].min() < min_visibility:
            return None
    q = mp_to_robot(p[idx])
    r = q[0] - q[1]                                  # right hip -> left hip
    t = (q[2] + q[3]) / 2 - (q[0] + q[1]) / 2        # hip midpoint -> shoulder midpoint
    if np.linalg.norm(r) < 1e-6 or np.linalg.norm(t) < 1e-6:
        return None
    yaw = math.atan2(-r[0], r[1])
    roll = math.atan2(r[2], math.hypot(r[0], r[1]))
    pitch = math.atan2(t[0], t[2])
    return yaw, roll, pitch


@dataclass(frozen=True)
class SwayState:
    waist: dict | None
    state: str                  # calibrating | active | held


def _db(d, db):
    return 0.0 if abs(d) <= db else d - math.copysign(db, d)


class SwayFollower:
    def __init__(self, cfg: SwayConfig):
        self.cfg = cfg
        self.recalibrate()

    def recalibrate(self):
        self.neutral, self._calib = None, []
        self.out, self._t = None, None

    def update(self, t, pose, visibility) -> SwayState:
        c = self.cfg
        a = operator_angles(pose, visibility, c.min_visibility)
        if a is None:
            if self.neutral is None:
                self._calib = []
                return SwayState(None, "calibrating")
            return SwayState(None if self.out is None else dict(self.out), "held")
        if self.neutral is None:
            self._calib.append((t, a))
            arr = np.array([x for _, x in self._calib])
            if np.ptp(arr, axis=0).max() > c.calib_max_spread_rad:
                self._calib = [(t, a)]
            elif t - self._calib[0][0] >= c.calib_s:
                self.neutral = tuple(np.median(arr, axis=0))
                self.out, self._t = dict.fromkeys(WAIST, 0.0), t
                self._calib = []
                return SwayState(dict(self.out), "active")
            return SwayState(None, "calibrating")
        target = {n: _db(x - x0, c.deadband_rad) for n, x, x0 in zip(WAIST, a, self.neutral)}
        k = 1.0 - math.exp(-max(0.0, t - self._t) / c.tau_s)
        for n in WAIST:
            v = self.out[n] + k * (target[n] - self.out[n])
            self.out[n] = target[n] if abs(v - target[n]) < 1e-4 else v
        self._t = t
        return SwayState(dict(self.out), "active")
