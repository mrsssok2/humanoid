"""Safety gate for the stage-2 policy's 29 joint targets (pure Python; flag rl_stage2_live). The safety node is the only
publisher of actuator commands (version A: to the MuJoCo sim node on RL_ACTUATOR); the policy publishes to RL_TARGET.

step(target, target_t, mode, now, measured, allowed, stop, fallen) -> RLCmd(q, status), first match wins:
  fallen   -> freeze at the MEASURED pose, latched until reset()          (the plan's fall fallback)
  stopped  -> a stop this tick is latched at `now` (also when not allowed) and this tick's target is never applied;
              clear_stop() is called for a mode message that arrives after the stop's tick (arbiter rule)
  stand-only (not allowed = wrong mode, or a stop latched): a FRESH "stand" target passes (status "stand"; while stopped
              it must be stamped after the stop); a fresh track / pre-stop target holds ("stopped" / "blocked"); NO fresh
              target for stand_fresh_s -> "fallback" = PD hold at the last passed command (fallback_events counts each
              entry; the safety node logs it). The policy's stand is what keeps the MuJoCo G1 up: on the PD hold alone
              it falls in ~1.5 s (INC-0067), so a stop RELIES on the policy. Track targets never pass here.
  stale    -> no target or older than stale_timeout_s: hold
  clamped / rate_limited / ok -> limits from URDF + safety.yaml, per-tick speed from the safety.yaml caps
engaged: False until a target has passed; the safety node publishes no actuator command before.
Clamp numbers come only from safety.yaml (rl_limits); none are written here."""
from __future__ import annotations

from dataclasses import dataclass

RL_TARGET = "/humanoid/rl/target"            # stage2_policy_node -> safety node (JointState, frame_id = mode)
RL_ACTUATOR = "/humanoid/rl/actuator_cmd"    # safety node -> MuJoCo sim node (JointState)
RL_STATUS = "/humanoid/rl/status"            # stage2_policy_node status (String, JSON: mode, status)
RL_SIM_JOINTS = "/humanoid/rl/sim/joint_states"
RL_SIM_IMU = "/humanoid/rl/sim/imu"
RL_SIM_ODOM = "/humanoid/rl/sim/odom"

_LEG_GROUPS = ("hip", "knee", "ankle")


def rl_limits(cfg, model, joints):
    lim, caps = {}, {}
    for n in joints:
        lo, hi = model.joints[n].lower, model.joints[n].upper
        is_leg = any(g in n for g in _LEG_GROUPS)
        olo, ohi = (cfg.leg_limits if is_leg else cfg.joint_limits).get(n, (None, None))
        lim[n] = (lo if olo is None else max(lo, olo), hi if ohi is None else min(hi, ohi))
        caps[n] = next(v for g, v in cfg.leg_velocity_caps.items() if g in n) if is_leg else cfg.vcap(n)
    return lim, caps


@dataclass(frozen=True)
class RLCmd:
    q: dict
    status: str


class RLGate:
    def __init__(self, limits: dict, caps: dict, rate_hz: float, stale_timeout_s: float, stand_fresh_s: float | None = None):
        self.names = list(limits)
        self.limits = dict(limits)
        self.step_max = {n: caps[n] / rate_hz for n in self.names}
        self.timeout = stale_timeout_s
        self.fresh = stale_timeout_s if stand_fresh_s is None else stand_fresh_s
        self.fallback_events, self._in_fallback = 0, False
        self.last = None
        self.stop_t = None
        self.fallen = None
        self.engaged = False                 # True once a target has passed (the safety node publishes nothing before)

    def reset(self, measured):
        self.stop_t, self.fallen, self.engaged = None, None, False
        self.last = {n: float(measured.get(n, 0.0)) for n in self.names}

    def clear_stop(self, now):
        self.stop_t = None

    def _move(self, target, status):
        q = {}
        for n in self.names:
            want = float(target.get(n, self.last[n]))
            lo, hi = self.limits[n]
            c = min(hi, max(lo, want))
            if c != want and status == "ok":
                status = "clamped"
            d = c - self.last[n]
            if abs(d) > self.step_max[n] + 1e-12:
                c = self.last[n] + (self.step_max[n] if d > 0 else -self.step_max[n])
                if status == "ok":
                    status = "rate_limited"
            q[n] = c
        self.last = q
        self.engaged = True
        return RLCmd(dict(q), status)

    def step(self, target, target_t, mode, now, measured, allowed, stop, fallen) -> RLCmd:
        if self.last is None:
            self.last = {n: float(measured.get(n, 0.0)) for n in self.names}
        if self.fallen is not None or fallen:
            if self.fallen is None:
                self.fallen = {n: float(measured.get(n, self.last[n])) for n in self.names}
            self.last = dict(self.fallen)
            return RLCmd(dict(self.fallen), "fallen")
        if stop:
            self.stop_t = now
            return RLCmd(dict(self.last), "stopped")
        if not allowed or self.stop_t is not None:     # stand-only: the policy's stand keeps the robot up (INC-0067)
            if target is None or target_t is None or now - target_t > self.fresh:
                if not self._in_fallback:
                    self.fallback_events += 1
                self._in_fallback = True               # FALLBACK: PD hold at the last passed command (logged)
                return RLCmd(dict(self.last), "fallback")
            self._in_fallback = False
            if mode != "stand" or (self.stop_t is not None and target_t <= self.stop_t):
                return RLCmd(dict(self.last), "stopped" if self.stop_t is not None else "blocked")
            return self._move(target, "stand")
        self._in_fallback = False
        if target is None or target_t is None or now - target_t > self.timeout:
            return RLCmd(dict(self.last), "stale")
        return self._move(target, "ok")
