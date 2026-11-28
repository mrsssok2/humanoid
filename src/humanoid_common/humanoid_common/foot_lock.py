"""Full-body emulator v2: base position from the FEET (pure Python; humanoid_common, used by the safety node on the
MEASURED legs). Flag camera_full_body. KINEMATIC: no contact
physics; the pelvis pose is computed and set.

Feet that are down stay locked at their world xy; the pelvis xy follows from them through the leg FK (mean over the
down feet). A foot is lifted when its ankle is more than lift_m above the other; when it comes down it is re-locked
where it is (a step if it moved more than step_min_m). Hips shaken over planted feet therefore move no foot and the
base does not travel. Height: the lower ankle stays at its standing height (squat lowers the pelvis), plus flight =
pelvis rise not explained by the legs (from the image) beyond flight_deadband_m (a jump).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import yaml


def _default_path() -> Path:
    src = Path(__file__).resolve().parents[1] / "config/foot_lock.yaml"
    if src.exists():
        return src
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory("humanoid_common")) / "config/foot_lock.yaml"
    except Exception:  # noqa: BLE001
        return src


DEFAULT_FOOT_LOCK_CONFIG = _default_path()


@dataclass(frozen=True)
class FootLockConfig:
    stand_z: float
    lift_m: float
    step_min_m: float
    flight_deadband_m: float


def load_foot_lock_config(path=None) -> FootLockConfig:
    path = Path(path or DEFAULT_FOOT_LOCK_CONFIG)
    d = yaml.safe_load(path.read_text()) or {}
    names = [f.name for f in fields(FootLockConfig)]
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
    return FootLockConfig(**vals)


@dataclass(frozen=True)
class BaseState:
    pos: tuple
    stance: str
    steps: int
    feet: dict


class FootLock:
    def __init__(self, cfg: FootLockConfig):
        from humanoid_common.kinematics import URDFModel
        from humanoid_common.paths import G1PL_URDF
        m = URDFModel(G1PL_URDF)
        self.cfg = cfg
        self.ch = {s: m.chain("pelvis", f"{s}_ankle_roll_link") for s in ("left", "right")}
        a0 = min(self._ankle({}, s)[2] for s in self.ch)
        self.floor = cfg.stand_z + a0
        self.lock = {"left": None, "right": None}
        self.pelvis_xy = np.zeros(2)
        self.steps = 0
        self._last = {"left": None, "right": None}         # where each foot was locked before it lifted

    def _ankle(self, q, side):
        ch = self.ch[side]
        return ch.fk(np.array([float(q.get(n, 0.0)) for n in ch.joint_names])).joint_origin(f"{side}_ankle_pitch_joint")

    def update(self, q_legs, R_base, flight_m=0.0) -> BaseState:
        c = self.cfg
        R = np.asarray(R_base, float)
        w = {s: R @ self._ankle(q_legs, s) for s in self.ch}
        dz = w["left"][2] - w["right"][2]
        down = {"left": dz <= c.lift_m, "right": dz >= -c.lift_m}
        # feet that just came down (or the first frame): lock where they are, with the previous pelvis
        for s in self.ch:
            if down[s] and self.lock[s] is None:
                spot = self.pelvis_xy + w[s][:2]
                if self._last.get(s) is not None and np.linalg.norm(spot - self._last[s]) > c.step_min_m:
                    self.steps += 1
                self.lock[s] = spot
            elif not down[s] and self.lock[s] is not None:
                self._last[s] = self.lock[s]
                self.lock[s] = None
        est = [self.lock[s] - w[s][:2] for s in self.ch if down[s] and self.lock[s] is not None]
        if est:
            self.pelvis_xy = np.mean(est, axis=0)
        z = self.floor - min(w["left"][2], w["right"][2]) + max(0.0, float(flight_m) - c.flight_deadband_m)
        stance = "both" if all(down.values()) else ("left" if down["left"] else "right")
        feet = {s: np.array([*(self.pelvis_xy + w[s][:2]), z + w[s][2]]) for s in self.ch}
        return BaseState((float(self.pelvis_xy[0]), float(self.pelvis_xy[1]), float(z)), stance, self.steps, feet)
