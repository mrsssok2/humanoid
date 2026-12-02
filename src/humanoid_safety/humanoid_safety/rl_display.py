"""Version A display path (flag rl_stage2_live, default off). Gazebo only RENDERS: the safety node forwards the MEASURED
MuJoCo state (joints + pelvis pose with its full orientation) to the Gazebo controllers / kinematic base, and moves the
G1+ neck (not simulated) kinematically from the operator's target through its own RLGate (limits / caps; stop wins).
Pure Python (no rclpy)."""
from __future__ import annotations

from dataclasses import dataclass

from humanoid_safety.rl_gate import RLGate

CAPTION = ("physics: MuJoCo (stock G1, 29 DoF, the policy's training model) | rendering: Gazebo (display only) | "
           "G1+ neck moved kinematically (not simulated)")
DISPLAY_CAPTION = "/humanoid/display/caption"


@dataclass
class DisplayOut:
    upper: dict | None
    legs: dict | None
    pose: tuple | None
    status: str


class RLDisplay:
    def __init__(self, upper_names, leg_names, neck_names, neck_limits, neck_caps, rate_hz, stale_timeout_s):
        self.upper, self.legs, self.neck = list(upper_names), list(leg_names), list(neck_names)
        self.body = [n for n in self.upper if n not in self.neck]
        self.neck_gate = RLGate({n: neck_limits[n] for n in self.neck}, neck_caps, rate_hz, stale_timeout_s)
        self.neck_gate.reset({n: 0.0 for n in self.neck})

    def clear_stop(self, now):
        self.neck_gate.clear_stop(now)

    def step(self, sim_q, sim_pose, neck_target, neck_t, now, stop) -> DisplayOut:
        tgt = None if neck_target is None else {n: neck_target[n] for n in self.neck if n in neck_target}
        if neck_target is not None and not tgt:
            tgt = None
        nk = self.neck_gate.step(tgt, neck_t if tgt else None, "track", now, {}, True, stop, False)
        if sim_q is None or sim_pose is None or any(n not in sim_q for n in self.body + self.legs):
            return DisplayOut(None, None, None, "no_sim")
        upper = {n: float(sim_q[n]) for n in self.body}
        upper.update(nk.q)
        return DisplayOut({n: upper[n] for n in self.upper}, {n: float(sim_q[n]) for n in self.legs}, sim_pose, "ok")
