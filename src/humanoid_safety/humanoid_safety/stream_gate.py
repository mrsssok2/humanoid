"""Streaming gate for camera/teach mode: one target pose per tick -> one safe command (pure Python).

Unlike whole trajectories (refused if unsafe), a live stream must keep flowing, so each tick:
  invalid target (unknown joint, non-finite)   -> hold last command      (status "invalid")
  no target / older than stale_timeout         -> hold last command      ("stale_hold")
  clamp to joint limits                                                   ("clamped")
  per-tick step <= velocity cap / rate                                    ("rate_limited")
  resulting pose in self-collision              -> hold last command      ("collision_hold")
`current` is the last command sent (the caller keeps it), so holds are exact.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .trajectory_filter import UPPER_BODY_JOINTS


@dataclass
class GateOut:
    command: dict
    status: str


class StreamGate:
    def __init__(self, safety_filter, rate_hz: float = 50.0, stale_timeout: float = 0.3):
        self.sf, self.rate_hz, self.stale_timeout = safety_filter, rate_hz, stale_timeout
        self.max_step = {n: safety_filter.vcap(n) / rate_hz for n in UPPER_BODY_JOINTS}   # caps from config

    def step(self, target, t_target, now, current) -> GateOut:
        hold = lambda s: GateOut(dict(current), s)  # noqa: E731
        if target is None or t_target is None or now - t_target > self.stale_timeout:
            return hold("stale_hold")
        if set(target) - set(UPPER_BODY_JOINTS) or not all(np.isfinite(float(v)) for v in target.values()):
            return hold("invalid")
        status = "ok"
        cmd = {}
        for n in UPPER_BODY_JOINTS:
            v = float(target.get(n, current[n]))
            lo, hi = self.sf.limits[n]
            c = min(max(v, lo), hi)
            if c != v:
                status = "clamped"
            d = c - current[n]
            m = self.max_step[n]
            if abs(d) > m:
                c = current[n] + np.sign(d) * m
                status = "rate_limited"
            cmd[n] = float(c)
        if self.sf.min_clearance(cmd)[0] < 0:
            return hold("collision_hold")
        return GateOut(cmd, status)
