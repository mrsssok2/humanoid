"""Safety gate for the full-body emulator's base POSE (pure Python; KINEMATIC: the pose is set, nothing balances).
Numbers come from safety.yaml full_body. Pose = (x, y, z, roll, yaw).
  starts at (0, 0, stand_z, 0, 0); per tick moves toward the request by at most max_speed_xy (xy as a vector),
  max_speed_z, max_ang_speed (each / rate_hz); roll within +-max_roll, yaw within +-max_yaw, z within
  stand_z + z_range_m. blocked / stale / invalid -> hold the last pose; freeze() -> hold where it is (stop).
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PoseCmd:
    pose: tuple
    status: str


def _lim(v, m):
    return max(-m, min(m, v))


class BasePoseGate:
    def __init__(self, cfg, stand_z: float, rate_hz: float):
        fb = cfg.full_body
        self.vxy, self.vz, self.w = (fb[k] / rate_hz for k in ("max_speed_xy_m_s", "max_speed_z_m_s", "max_ang_speed_rad_s"))
        self.roll, self.yaw, self.timeout = fb["max_roll_rad"], fb["max_yaw_rad"], fb["stale_timeout_s"]
        self.zlo, self.zhi = stand_z + fb["z_range_m"][0], stand_z + fb["z_range_m"][1]
        self.last = (0.0, 0.0, float(stand_z), 0.0, 0.0)

    def freeze(self):
        """Stop: the held pose is where the base is now (the gate output is what was set)."""

    def step(self, req, req_t, now, allowed) -> PoseCmd:
        if not allowed:
            return PoseCmd(self.last, "blocked")
        if req is None or req_t is None or now - req_t > self.timeout:
            return PoseCmd(self.last, "stale")
        try:
            x, y, z, r, yw = (float(v) for v in req)
        except (TypeError, ValueError):
            return PoseCmd(self.last, "invalid")
        if not all(math.isfinite(v) for v in (x, y, z, r, yw)):
            return PoseCmd(self.last, "invalid")
        status = "ok"
        tz, tr, ty = min(self.zhi, max(self.zlo, z)), _lim(r, self.roll), _lim(yw, self.yaw)
        if (tz, tr, ty) != (z, r, yw):
            status = "clamped"
        px, py, pz, pr, pyw = self.last
        dx, dy = x - px, y - py
        d = math.hypot(dx, dy)
        if d > self.vxy:
            dx, dy, status = dx * self.vxy / d, dy * self.vxy / d, "rate_limited"
        steps = []
        for cur, tgt, m in ((pz, tz, self.vz), (pr, tr, self.w), (pyw, ty, self.w)):
            e = tgt - cur
            if abs(e) > m:
                e, status = math.copysign(m, e), "rate_limited"
            steps.append(cur + e)
        self.last = (px + dx, py + dy, *steps)
        return PoseCmd(self.last, status)
