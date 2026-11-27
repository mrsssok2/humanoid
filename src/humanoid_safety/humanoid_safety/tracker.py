"""Completion tracking for a forwarded trajectory: "done" only when the time has elapsed AND the measured
joints are within `tol` of the final point; "aborted" if not reached within `settle` s after the end."""
from __future__ import annotations


class TrajectoryTracker:
    def __init__(self, final: dict, t_start: float, duration: float, tol: float = 0.05, settle: float = 1.0):
        self.final, self.t_start, self.duration, self.tol, self.settle = dict(final), t_start, duration, tol, settle
        self.status = "running"
        self.max_err = None

    def cancel(self):
        if self.status == "running":
            self.status = "cancelled"

    def update(self, now: float, joints: dict) -> str:
        if self.status != "running":
            return self.status
        if now < self.t_start + self.duration:
            return self.status
        err = max(abs(joints.get(n, float("inf")) - v) for n, v in self.final.items())
        self.max_err = err
        if err <= self.tol:
            self.status = "done"
        elif now > self.t_start + self.duration + self.settle:
            self.status = "aborted"
        return self.status
