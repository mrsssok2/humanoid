"""Full-body emulator: operator legs -> G1+ leg joints (pure Python + numpy). Flag camera_full_body. KINEMATIC: the
robot's legs copy the pose; nothing carries weight (the base is set directly, height from humanoid_control
kinematic_base.ground_height).

Direction matching on the real chain (hip_pitch -> hip_roll -> hip_yaw -> knee -> ankle_pitch -> ankle_roll), in the
pelvis frame R_pelvis (the operator's NEUTRAL pelvis frame, as for the arms with hip sway):
  thigh = hip -> knee, shank = knee -> ankle, foot = heel -> foot index (MediaPipe 23..32, 23/25/27/29/31 = subject's
  LEFT -> robot LEFT). Closed-form start (hip pitch / roll from the thigh, knee = thigh-shank angle, hip yaw from foot
  and shank, ankle pitch from the foot), then Gauss-Newton on the URDF FK so the robot's link directions match exactly.
  Ankle roll = 0 (one heel->toe vector cannot show it).
LegFollower: neutral calibration (standing = robot stand), per-leg visibility hold, pose-loss hold, low-pass. Not
clamped here: the safety node's LegGate clamps (URDF limits tightened by safety.yaml legs.joint_limit_overrides).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import yaml

from humanoid_common.joints import LEG_JOINTS

from .landmarks import mp_to_robot

IDX = {"left": (23, 25, 27, 29, 31), "right": (24, 26, 28, 30, 32)}       # hip, knee, ankle, heel, foot index
SOLVED = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch")


def _default_path() -> Path:
    src = Path(__file__).resolve().parents[2] / "config/legs.yaml"
    if src.exists():
        return src
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory("humanoid_teleop")) / "config/legs.yaml"
    except Exception:  # noqa: BLE001
        return src


DEFAULT_LEGS_CONFIG = _default_path()


@dataclass(frozen=True)
class LegsConfig:
    calib_s: float
    calib_max_spread_rad: float
    tau_s: float
    min_visibility: float


def load_legs_config(path=None) -> LegsConfig:
    path = Path(path or DEFAULT_LEGS_CONFIG)
    d = yaml.safe_load(path.read_text()) or {}
    names = [f.name for f in fields(LegsConfig)]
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
    return LegsConfig(**vals)


_CHAINS = {}


def _chain(side):
    if side not in _CHAINS:
        from humanoid_common.kinematics import URDFModel
        from humanoid_common.paths import G1PL_URDF
        _CHAINS[side] = URDFModel(G1PL_URDF).chain("pelvis", f"{side}_ankle_roll_link")
    return _CHAINS[side]


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else None


def _robot_dirs(side, x):
    """Robot thigh / shank / foot unit directions for the 5 solved angles x (ankle roll 0)."""
    ch = _chain(side)
    q = dict(zip((f"{side}_{n}_joint" for n in SOLVED), x))
    fr = ch.fk(np.array([q.get(n, 0.0) for n in ch.joint_names]))
    o = fr.joint_origin
    hip, knee, ankle = o(f"{side}_hip_roll_joint"), o(f"{side}_knee_joint"), o(f"{side}_ankle_pitch_joint")
    return np.concatenate([_unit(knee - hip), _unit(ankle - knee), fr.tip[:3, 0]])


def _closed_form(th, sh, ft):
    roll = math.asin(max(-1.0, min(1.0, th[1])))
    pitch = math.atan2(-th[0], -th[2])
    c, s = math.cos, math.sin
    F = np.array([[c(pitch), 0, s(pitch)], [0, 1, 0], [-s(pitch), 0, c(pitch)]]) @ \
        np.array([[1, 0, 0], [0, c(roll), -s(roll)], [0, s(roll), c(roll)]])
    knee = math.acos(max(-1.0, min(1.0, float(np.dot(th, sh)))))
    sl, fl = F.T @ sh, F.T @ ft
    # Yaw from the knee-bend direction (shank, weight sin knee) and the foot. The foot's horizontal direction in the
    # thigh frame is cos(knee + ankle) * (cos yaw, sin yaw): with the knee folded past 90 deg it points BACKWARD, so its
    # sign is taken from cos(knee) and its weight shrinks near knee = 90 deg (where that sign is unknown). Without
    # this the deep-kick yaw came out flipped by pi (mock teach check, 2026-11-28).
    ws = math.sin(knee)
    sgn = 1.0 if math.cos(knee) >= 0 else -1.0
    wf = abs(math.cos(knee)) * (1.0 - ws) + 1e-3
    yaw = math.atan2(ws * -sl[1] + wf * sgn * fl[1], ws * -sl[0] + wf * sgn * fl[0])
    G = F @ np.array([[c(yaw), -s(yaw), 0], [s(yaw), c(yaw), 0], [0, 0, 1]]) @ \
        np.array([[c(knee), 0, s(knee)], [0, 1, 0], [-s(knee), 0, c(knee)]])
    fg = G.T @ ft
    ankle = math.atan2(-fg[2], fg[0])
    return np.array([pitch, roll, yaw, knee, ankle])


def leg_angles(P_robot, R_pelvis, side):
    P = np.asarray(P_robot, float)
    i = IDX[side]
    if P.shape[0] < 33 or not np.all(np.isfinite(P[list(i)])):
        return None
    R = np.asarray(R_pelvis, float)
    hip, knee, ankle, heel, foot = (R.T @ P[k] for k in i)
    th, sh, ft = _unit(knee - hip), _unit(ankle - knee), _unit(foot - heel)
    if th is None or sh is None or ft is None:
        return None
    target = np.concatenate([th, sh, ft])
    x = _closed_form(th, sh, ft)
    for _ in range(12):                                   # Gauss-Newton on the URDF FK
        r = _robot_dirs(side, x) - target
        if float(r @ r) < 1e-16:
            break
        J = np.empty((9, 5))
        for k in range(5):
            dx = np.zeros(5)
            dx[k] = 1e-6
            J[:, k] = (_robot_dirs(side, x + dx) - target - r) / 1e-6
        step = np.linalg.lstsq(J, -r, rcond=None)[0]
        x = x + step
        if float(np.abs(step).max()) < 1e-10:
            break
    x0 = _closed_form(th, sh, ft)
    if not (0.0 <= x[3] <= math.pi and abs(math.remainder(x[2] - x0[2], math.tau)) < 0.5):
        x = x0                    # Gauss-Newton left the physical branch (knee bent backward / yaw flipped): keep the start
    x[2] = math.remainder(x[2], math.tau)
    out = {f"{side}_{n}_joint": float(v) for n, v in zip(SOLVED, x)}
    out[f"{side}_ankle_roll_joint"] = 0.0
    return out


@dataclass(frozen=True)
class LegState:
    q: dict | None
    valid: dict
    state: str                 # calibrating | active | held


class LegFollower:
    def __init__(self, cfg: LegsConfig):
        self.cfg = cfg
        self.offset, self._calib, self.out, self._t = None, [], None, None
        self.raw: dict = {}                      # last pre-filter targets (neutral removed), held per leg

    def _raw(self, pose_mp, vis, R):
        if pose_mp is None:
            return {}
        P = mp_to_robot(np.asarray(pose_mp, float))
        v = None if vis is None else np.asarray(vis, float)
        raw = {}
        for side, idx in IDX.items():
            if v is not None and (v.shape[0] < 33 or not np.all(np.isfinite(v[list(idx)]))
                                  or v[list(idx)].min() < self.cfg.min_visibility):
                continue
            a = leg_angles(P, R, side)
            if a is not None:
                raw[side] = a
        return raw

    def update(self, t, pose_mp, visibility, R_pelvis) -> LegState:
        c = self.cfg
        raw = self._raw(pose_mp, visibility, R_pelvis)
        valid = {s: s in raw for s in IDX}
        if self.offset is None:
            if len(raw) < 2:
                self._calib = []
                return LegState(None, valid, "calibrating")
            q = {**raw["left"], **raw["right"]}
            self._calib.append((t, q))
            arr = np.array([[x[n] for n in LEG_JOINTS] for _, x in self._calib])
            if np.ptp(arr, axis=0).max() > c.calib_max_spread_rad:
                self._calib = [(t, q)]
            elif t - self._calib[0][0] >= c.calib_s:
                self.offset = dict(zip(LEG_JOINTS, np.median(arr, axis=0)))
                self.out, self._t = dict.fromkeys(LEG_JOINTS, 0.0), t
                self._calib = []
                return LegState(dict(self.out), valid, "active")
            return LegState(None, valid, "calibrating")
        if not raw:
            return LegState(dict(self.out), valid, "held")
        k = 1.0 - math.exp(-max(0.0, t - self._t) / c.tau_s)
        self._t = t
        for side, a in raw.items():
            for n, v in a.items():
                tgt = v - self.offset[n]
                self.raw[n] = tgt
                y = self.out[n] + k * (tgt - self.out[n])
                self.out[n] = tgt if abs(y - tgt) < 1e-6 else y
        return LegState(dict(self.out), valid, "active")
