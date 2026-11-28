"""Full-body emulator: base POSITION from the operator's hip displacement (pure Python). Flag camera_full_body.
KINEMATIC: the base pose is set directly (humanoid_control.kinematic_base), nothing balances.

Pinhole model on the image anchor (protocol.image_anchor; image-height units, non-mirrored camera):
  left    = (hip_x - hip_x0) * torso_m / torso_len                      operator's left (image right) -> robot LEFT
  forward = torso_m / (2 tan(vfov / 2)) * (1 / torso_len0 - 1 / torso_len)   closer (bigger torso) -> forward
The base is then driven to that target with intent() (a fraction of safety.yaml walk.max_speed per axis); the safety
node scales, clamps and zeroes it on stop. Pose lost -> the target holds (the robot stays where it is).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import yaml


def _default_path() -> Path:
    src = Path(__file__).resolve().parents[1] / "config/body_follow.yaml"
    if src.exists():
        return src
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory("humanoid_teleop")) / "config/body_follow.yaml"
    except Exception:  # noqa: BLE001
        return src


DEFAULT_BODY_FOLLOW_CONFIG = _default_path()


@dataclass(frozen=True)
class BodyFollowConfig:
    torso_m: float
    vfov_deg: float
    calib_s: float
    calib_max_spread: float
    deadband_m: float
    u_per_m: float
    min_visibility: float


def load_body_follow_config(path=None) -> BodyFollowConfig:
    path = Path(path or DEFAULT_BODY_FOLLOW_CONFIG)
    d = yaml.safe_load(path.read_text()) or {}
    names = [f.name for f in fields(BodyFollowConfig)]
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
    if vals["vfov_deg"] >= 170 or vals["min_visibility"] >= 1:
        raise ValueError("vfov_deg must be < 170 and min_visibility < 1")
    return BodyFollowConfig(**vals)


def displacement_m(o, o0, cfg):
    k = 2 * math.tan(math.radians(cfg.vfov_deg) / 2)
    left = (o.hip_x - o0.hip_x) * cfg.torso_m / o.torso_len
    fwd = cfg.torso_m / k * (1.0 / o0.torso_len - 1.0 / o.torso_len)
    return fwd, left


@dataclass(frozen=True)
class FollowState:
    target: tuple | None
    state: str                  # calibrating | active | held


class BasePositionFollower:
    def __init__(self, cfg: BodyFollowConfig):
        self.cfg = cfg
        self.neutral, self._calib, self.target = None, [], None

    def _valid(self, o):
        return (o is not None and all(math.isfinite(v) for v in (o.hip_x, o.hip_y, o.torso_len, o.visibility))
                and o.torso_len > 0 and o.visibility >= self.cfg.min_visibility)

    def update(self, t, o) -> FollowState:
        if not self._valid(o):
            if self.neutral is None:
                self._calib = []
                return FollowState(None, "calibrating")
            return FollowState(self.target, "held")
        if self.neutral is None:
            self._calib.append((t, o))
            x = np.array([q.hip_x / q.torso_len for _, q in self._calib])
            s = np.array([q.torso_len for _, q in self._calib])
            if np.ptp(x) > self.cfg.calib_max_spread or np.ptp(s) / np.median(s) > self.cfg.calib_max_spread:
                self._calib = [(t, o)]
            elif t - self._calib[0][0] >= self.cfg.calib_s:
                from humanoid_teleop.walk import WalkObservation
                self.neutral = WalkObservation(float(np.median([q.hip_x for _, q in self._calib])),
                                               float(np.median([q.hip_y for _, q in self._calib])), float(np.median(s)), 1.0)
                self._calib, self.target = [], (0.0, 0.0)
                return FollowState(self.target, "active")
            return FollowState(None, "calibrating")
        self.target = displacement_m(o, self.neutral, self.cfg)
        return FollowState(self.target, "active")


def intent(target, base_xy, cfg):
    u = []
    for a, b in zip(target, base_xy):
        e = a - b
        u.append(0.0 if abs(e) <= cfg.deadband_m else float(max(-1.0, min(1.0, cfg.u_per_m * e))))
    return (u[0], u[1], 0.0)
