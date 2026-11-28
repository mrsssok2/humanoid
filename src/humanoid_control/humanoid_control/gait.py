"""KINEMATIC leg stepping animation (pure Python + numpy). Flag walk_leg_animation.

NOT walking: the base pose is set kinematically (kinematic_base); this only makes the legs swing in rhythm with the
commanded base velocity (/humanoid/base/cmd_vel, body frame x forward, y left, wz CCW), so the motion reads as steps.
Per leg (left phase psi = phi, right psi = phi + pi; left swings while sin(psi) > 0):
  foot offset from its stand position, pelvis frame:  d = -cos(psi) * stride / 2  along the commanded direction
  (the swing foot travels WITH the motion, the stance foot against it); hip_yaw = -cos(psi) * yaw_amp.
  knee = K sin(psi)^2 while swinging (K lifts the ankle by `lift`), hip pitch = -asin(dx / L) - knee / 2 (the knee bend
  barely shifts the foot fore-aft), ankle pitch = -(hip + knee) (sole level), hip roll = asin(dy / l), ankle roll =
  -hip roll. A direct parametrisation, not IK: IK near a straight knee is ill-conditioned (large knee jumps).
Speed s = |v / v_ref| (max over axes), low-passed (speed_tau_s): step frequency f_min..f_max, stride = v / (2 f).
Below stand_speed the legs settle to the stand pose (all 0) and the phase stops.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import yaml

from humanoid_common.joints import LEG_JOINTS


def _default_path() -> Path:
    src = Path(__file__).resolve().parents[1] / "config/gait.yaml"
    if src.exists():
        return src
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory("humanoid_control")) / "config/gait.yaml"
    except Exception:  # noqa: BLE001
        return src


DEFAULT_GAIT_CONFIG = _default_path()


@dataclass(frozen=True)
class GaitConfig:
    f_min_hz: float
    f_max_hz: float
    v_ref: tuple
    stride_gain: float
    max_stride_m: float
    max_hip_yaw_rad: float
    lift_m: float
    lift_full_speed: float
    speed_tau_s: float
    stand_speed: float


def load_gait_config(path=None) -> GaitConfig:
    path = Path(path or DEFAULT_GAIT_CONFIG)
    d = yaml.safe_load(path.read_text()) or {}
    names = [f.name for f in fields(GaitConfig)]
    if not isinstance(d, dict) or set(d) != set(names):
        raise ValueError(f"{path}: keys must be exactly {names}")
    vals = {}
    for k in names:
        v = d[k]
        try:
            v = tuple(float(x) for x in v) if k == "v_ref" else float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{k}: bad value {d[k]!r}") from None
        vv = v if isinstance(v, tuple) else (v,)
        if (k == "v_ref" and len(vv) != 3) or not all(math.isfinite(x) and x > 0 for x in vv):
            raise ValueError(f"{k} must be finite and > 0, got {d[k]!r}")
        vals[k] = v
    if vals["f_min_hz"] >= vals["f_max_hz"]:
        raise ValueError("f_min_hz must be < f_max_hz")
    return GaitConfig(**vals)


def _leg_geometry():
    from humanoid_common.kinematics import URDFModel
    from humanoid_common.paths import G1PL_URDF
    ch = URDFModel(G1PL_URDF).chain("pelvis", "left_ankle_roll_link")
    fr = ch.fk(np.zeros(len(ch.joint_names)))
    o = {n: fr.joint_origin(n) for n in ch.joint_names}
    hip, knee, ankle = o["left_hip_pitch_joint"], o["left_knee_joint"], o["left_ankle_pitch_joint"]
    # sagittal (x, z) vectors; the stand pose is q = 0
    return np.array([knee[0] - hip[0], knee[2] - hip[2]]), np.array([ankle[0] - knee[0], ankle[2] - knee[2]]), \
        float(abs(ankle[2] - o["left_hip_roll_joint"][2]))


class Gait:
    def __init__(self, cfg: GaitConfig):
        self.cfg = cfg
        self.thigh, self.shank, self.roll_len = _leg_geometry()
        self.L = float(np.linalg.norm(self.thigh) + np.linalg.norm(self.shank))     # hip pitch -> ankle, ~ straight
        self.v = np.zeros(3)
        self.phase, self.freq_hz, self._t = 0.0, 0.0, None

    def step(self, t: float, v) -> dict:
        c = self.cfg
        v = np.array([float(x) if math.isfinite(float(x)) else 0.0 for x in v])
        dt = 0.0 if self._t is None else max(0.0, t - self._t)
        self._t = t
        a = 1.0 - math.exp(-dt / c.speed_tau_s) if dt > 0 else 0.0
        self.v += a * (v - self.v)
        s = float(np.max(np.abs(self.v) / np.array(c.v_ref)))
        if s < c.stand_speed:
            if np.all(np.abs(v) / np.array(c.v_ref) < c.stand_speed):
                self.v[np.abs(self.v) / np.array(c.v_ref) < c.stand_speed * 0.05] = 0.0
            self.freq_hz = 0.0
            return dict.fromkeys(LEG_JOINTS, 0.0)
        self.freq_hz = c.f_min_hz + (c.f_max_hz - c.f_min_hz) * min(1.0, s)
        self.phase = (self.phase + 2 * math.pi * self.freq_hz * dt) % (2 * math.pi)
        stride = np.clip(c.stride_gain * self.v[:2] / (2 * self.freq_hz), -c.max_stride_m, c.max_stride_m)
        yaw_amp = float(np.clip(self.v[2] / c.v_ref[2], -1, 1)) * c.max_hip_yaw_rad
        # fade in over the first part of the speed range so nothing jumps at stand_speed
        fade = min(1.0, (s - c.stand_speed) / max(c.lift_full_speed - c.stand_speed, 1e-9))
        lift = c.lift_m * fade
        out = {}
        for side, off in (("left", 0.0), ("right", math.pi)):
            psi = self.phase + off
            sw = -math.cos(psi)
            dx, dy = sw * stride[0] / 2 * fade, sw * stride[1] / 2 * fade
            kn = 2 * math.acos(1 - lift / self.L) * max(0.0, math.sin(psi)) ** 2   # lifts the ankle by `lift`
            hp = -math.asin(max(-1.0, min(1.0, dx / self.L))) - kn / 2        # thigh forward by half the knee bend
            roll = math.asin(max(-1.0, min(1.0, dy / self.roll_len)))
            out[f"{side}_hip_pitch_joint"] = hp
            out[f"{side}_knee_joint"] = kn
            out[f"{side}_ankle_pitch_joint"] = -(hp + kn)
            out[f"{side}_hip_roll_joint"] = roll
            out[f"{side}_ankle_roll_joint"] = -roll
            out[f"{side}_hip_yaw_joint"] = sw * yaw_amp * fade
        return out
