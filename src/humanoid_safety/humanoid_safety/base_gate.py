"""Safety gate for the base velocity of the KINEMATIC walking MVP (pure Python). Numbers come from safety.yaml (walk).

step(u, u_t, now, allowed): u = walk intent per axis as a fraction of walk.max_speed (humanoid_teleop.walk).
  blocked  allowed is False (stopped / mode != camera / flag off)       -> zero
  invalid  not 3 finite numbers                                         -> zero
  stale    no request, or older than walk.request_timeout_s             -> zero
  clamped  some |u| > 1: that axis limited to +-max
  ok       v = u * max
The output never exceeds max_speed on any axis. Stop is applied by the node at once (zero published in _apply_stop).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

ZERO = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class BaseCmd:
    v: tuple
    status: str


class BaseVelocityGate:
    def __init__(self, cfg):
        self.vmax = tuple(cfg.walk_max_speed)
        self.timeout = cfg.walk_request_timeout_s

    def step(self, u, u_t, now, allowed: bool) -> BaseCmd:
        if not allowed:
            return BaseCmd(ZERO, "blocked")
        if u is None or u_t is None:
            return BaseCmd(ZERO, "stale")
        try:
            vals = tuple(float(x) for x in u)
        except (TypeError, ValueError):
            return BaseCmd(ZERO, "invalid")
        if len(vals) != len(self.vmax) or not all(math.isfinite(x) for x in vals):
            return BaseCmd(ZERO, "invalid")
        if now - u_t > self.timeout:
            return BaseCmd(ZERO, "stale")
        clamped = any(abs(x) > 1 for x in vals)
        v = tuple(max(-1.0, min(1.0, x)) * m for x, m in zip(vals, self.vmax))
        return BaseCmd(v, "clamped" if clamped else "ok")
