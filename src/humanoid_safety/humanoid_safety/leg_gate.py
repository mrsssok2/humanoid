"""Safety gate for the KINEMATIC leg animation (pure Python). Speed caps come from safety.yaml (legs), positions are
clamped to the URDF limits; the legs never carry weight (the base pose is set kinematically).

step(target, target_t, now, measured, allowed) -> LegCmd(q, status)
  blocked       allowed False (stop / mode != camera / flag off) -> hold the last command (measured on the first call);
                on stop the node calls freeze(measured) first, so the hold is where the legs ARE
  stale         no target, or older than legs.stale_timeout_s     -> hold
  clamped       target outside the URDF limits                   -> limited to them
  rate_limited  some joint wanted more than cap(group) / rate_hz this tick
  ok
"""
from __future__ import annotations

from dataclasses import dataclass

from humanoid_common.joints import LEG_JOINTS


def leg_limits(cfg, model) -> dict:
    """URDF limits of the leg joints, tightened (never loosened) by safety.yaml legs.joint_limit_overrides."""
    out = {}
    for n in LEG_JOINTS:
        lo, hi = model.joints[n].lower, model.joints[n].upper
        olo, ohi = cfg.leg_limits.get(n, (None, None))
        out[n] = (lo if olo is None else max(lo, olo), hi if ohi is None else min(hi, ohi))
    return out


@dataclass(frozen=True)
class LegCmd:
    q: dict
    status: str


class LegGate:
    def __init__(self, cfg, limits: dict, rate_hz: float):
        self.limits = {n: limits[n] for n in LEG_JOINTS}
        self.step_max = {n: next(v for g, v in cfg.leg_velocity_caps.items() if g in n) / rate_hz for n in LEG_JOINTS}
        self.timeout = cfg.leg_stale_timeout_s
        self.last = None

    def freeze(self, measured):
        """Stop: hold where the legs ARE (measured), not where the last command was heading."""
        base = self.last or {}
        self.last = {n: float(measured.get(n, base.get(n, 0.0))) for n in LEG_JOINTS}

    def step(self, target, target_t, now, measured, allowed) -> LegCmd:
        if self.last is None:
            self.last = {n: float(measured.get(n, 0.0)) for n in LEG_JOINTS}
        if not allowed:
            return LegCmd(dict(self.last), "blocked")
        if target is None or target_t is None or now - target_t > self.timeout:
            return LegCmd(dict(self.last), "stale")
        status, q = "ok", {}
        for n in LEG_JOINTS:
            want = float(target.get(n, self.last[n]))
            lo, hi = self.limits[n]
            c = min(hi, max(lo, want))
            if c != want:
                status = "clamped"
            d = c - self.last[n]
            if abs(d) > self.step_max[n]:
                c = self.last[n] + (self.step_max[n] if d > 0 else -self.step_max[n])
                if status == "ok":
                    status = "rate_limited"
            q[n] = c
        self.last = q
        return LegCmd(dict(q), status)
