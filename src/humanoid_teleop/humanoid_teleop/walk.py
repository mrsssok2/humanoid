"""Live walking intent from the operator's hips (pure Python). KINEMATIC MVP behind flag camera_walk_kinematic.

The output is a walking INTENT u = (ux forward, uy left, uw CCW), each a fraction of the max speed in [-1, 1]. The
m/s numbers live only in humanoid_safety's safety.yaml; the safety node scales, clamps, and zeroes it on stop. The
robot base is then moved kinematically (humanoid_control.kinematic_base): no balance, no stepping legs.

Inputs per frame (WalkObservation): the image-space anchor from the sender (protocol.image_anchor: hip midpoint and
torso length in image-height units, min visibility) and optionally the hip yaw from the world landmarks
(hip_yaw_from_world). Non-mirrored camera: the operator stepping to THEIR left moves the hips to image right
(+hip_x) -> uy > 0 -> the robot goes to ITS left (anatomical copy, no swap). Stepping toward the camera makes the
torso bigger -> ux > 0.

Pipeline per axis: displacement vs a calibrated neutral -> deadband (exact zero inside) -> linear to full scale,
saturated at 1 -> first-order low-pass (tau_s). Pose lost / stop -> zero in the same call; the filter restarts
from zero afterwards (its first sample only sets the time).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import yaml

from .retarget.landmarks import L_HIP, R_HIP, mp_to_robot


def _default_path() -> Path:
    src = Path(__file__).resolve().parents[1] / "config/walk.yaml"
    if src.exists():
        return src
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory("humanoid_teleop")) / "config/walk.yaml"
    except Exception:  # noqa: BLE001
        return src


DEFAULT_WALK_CONFIG = _default_path()
ZERO = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class WalkConfig:
    deadband_lat: float
    full_scale_lat: float
    deadband_fwd: float
    full_scale_fwd: float
    deadband_yaw: float
    full_scale_yaw: float
    tau_s: float
    calib_s: float
    calib_max_spread: float
    lost_timeout_s: float
    min_visibility: float


def load_walk_config(path=None) -> WalkConfig:
    path = Path(path or DEFAULT_WALK_CONFIG)
    d = yaml.safe_load(path.read_text()) or {}
    names = [f.name for f in fields(WalkConfig)]
    if not isinstance(d, dict) or set(d) != set(names):
        raise ValueError(f"{path}: keys must be exactly {names}")
    vals = {}
    for k in names:
        try:
            v = float(d[k])
        except (TypeError, ValueError):
            raise ValueError(f"{k} must be a number, got {d[k]!r}") from None
        if not math.isfinite(v) or v <= 0:
            raise ValueError(f"{k} must be finite and > 0, got {d[k]!r}")
        vals[k] = v
    for ax in ("lat", "fwd", "yaw"):
        if vals[f"deadband_{ax}"] >= vals[f"full_scale_{ax}"]:
            raise ValueError(f"deadband_{ax} must be < full_scale_{ax}")
    if vals["min_visibility"] >= 1:
        raise ValueError("min_visibility must be in (0, 1)")
    return WalkConfig(**vals)


def hip_yaw_from_world(pose_world_mp) -> float | None:
    """Yaw of the hip line in robot axes; + = operator turned to their left (CCW from above). None on bad input."""
    if pose_world_mp is None:
        return None
    p = np.asarray(pose_world_mp, float)
    if p.shape[0] < 33 or not np.all(np.isfinite(p[[L_HIP, R_HIP]])):
        return None
    r = mp_to_robot(p[L_HIP] - p[R_HIP])
    if math.hypot(r[0], r[1]) < 1e-6:
        return None
    return math.atan2(-r[0], r[1])


@dataclass(frozen=True)
class WalkObservation:
    hip_x: float
    hip_y: float
    torso_len: float
    visibility: float
    hip_yaw: float | None = None


@dataclass(frozen=True)
class WalkCommand:
    u: tuple
    state: str                 # calibrating | active | lost | stopped


def _shape(d, db, fs):
    a = abs(d)
    if a <= db:
        return 0.0
    return math.copysign(min(1.0, (a - db) / (fs - db)), d)


class WalkIntent:
    def __init__(self, cfg: WalkConfig):
        self.cfg = cfg
        self.stopped = False
        self.recalibrate()

    # ------------------------------------------------------------ control
    def recalibrate(self):
        self.neutral = None
        self._calib = []          # (t, obs)
        self._reset_filter()

    def stop(self):
        self.stopped = True
        self._reset_filter()

    def resume(self):
        self.stopped = False
        self._reset_filter()

    def _reset_filter(self):
        self._u = np.zeros(3)
        self._t = None
        self._last_valid_t = None

    # ------------------------------------------------------------ helpers
    def _valid(self, o):
        return (o is not None and all(math.isfinite(v) for v in (o.hip_x, o.hip_y, o.torso_len, o.visibility))
                and o.torso_len > 0 and o.visibility >= self.cfg.min_visibility)

    def _calibrate(self, t, o):
        c = self.cfg
        self._calib.append((t, o))
        x = np.array([q.hip_x / q.torso_len for _, q in self._calib])
        s = np.array([q.torso_len for _, q in self._calib])
        # spread in torso lengths (lateral) and relative size (forward); moving restarts the window
        if np.ptp(x) > c.calib_max_spread or np.ptp(s) / np.median(s) > c.calib_max_spread:
            self._calib = [(t, o)]
            return
        if t - self._calib[0][0] >= c.calib_s:
            yaws = [q.hip_yaw for _, q in self._calib if q.hip_yaw is not None and math.isfinite(q.hip_yaw)]
            self.neutral = (float(np.median([q.hip_x for _, q in self._calib])),
                            float(np.median(s)), float(np.median(yaws)) if yaws else None)
            self._calib = []
            self._reset_filter()

    # ------------------------------------------------------------ per frame
    def update(self, t: float, o: WalkObservation | None) -> WalkCommand:
        if self.stopped:
            return WalkCommand(ZERO, "stopped")
        if not self._valid(o):
            self._reset_filter()
            if self.neutral is None:
                self._calib = []
                return WalkCommand(ZERO, "calibrating")
            return WalkCommand(ZERO, "lost")
        if self.neutral is None:
            self._calibrate(t, o)
            return WalkCommand(ZERO, "calibrating" if self.neutral is None else "active")
        c, (x0, s0, yaw0) = self.cfg, self.neutral
        target = np.array([
            _shape(o.torso_len / s0 - 1.0, c.deadband_fwd, c.full_scale_fwd),
            _shape((o.hip_x - x0) / s0, c.deadband_lat, c.full_scale_lat),
            0.0 if (o.hip_yaw is None or yaw0 is None or not math.isfinite(o.hip_yaw))
            else _shape(math.remainder(o.hip_yaw - yaw0, math.tau), c.deadband_yaw, c.full_scale_yaw)])
        if self._t is not None:
            a = 1.0 - math.exp(-max(0.0, t - self._t) / c.tau_s)
            self._u = self._u + a * (target - self._u)
            near = np.abs(self._u - target) < 1e-3          # land exactly on the target (0 inside the deadband, +-1)
            self._u[near] = target[near]
        self._t = self._last_valid_t = t
        return WalkCommand(tuple(float(v) for v in self._u), "active")

    def tick(self, t: float) -> WalkCommand:
        """Watchdog: no valid frame for > lost_timeout_s -> zero."""
        if self.stopped:
            return WalkCommand(ZERO, "stopped")
        if self.neutral is None:
            return WalkCommand(ZERO, "calibrating")
        if self._last_valid_t is None or t - self._last_valid_t > self.cfg.lost_timeout_s:
            self._reset_filter()
            return WalkCommand(ZERO, "lost")
        return WalkCommand(tuple(float(v) for v in self._u), "active")
