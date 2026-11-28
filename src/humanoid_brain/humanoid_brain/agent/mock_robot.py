"""Mock robot: simulated clock, one trajectory at a time, task events. Stands in for ROS + Gazebo.

execute(traj) -> task id ("started"). The task finishes only when simulated time passes its duration
(`advance` / `run_until_idle`), so a reply can never claim completion early. stop() cancels at once.
inject_fault(reason, at_fraction) makes the next task fail midway (tests the no-false-claims rule).
In camera/teach mode, feed_camera() moves the robot like the retargeter would, and records in teach mode.
"""
from __future__ import annotations

from ..motion import Clip, ClipRecorder
from ..safety import UPPER_BODY_JOINTS


class MockRobot:
    def __init__(self):
        self.t = 0.0
        self.mode = "command"
        self.joints = dict.fromkeys(UPPER_BODY_JOINTS, 0.0)
        from humanoid_common.joints import LEG_JOINTS
        self.body = {**dict.fromkeys(LEG_JOINTS, 0.0), "base_x": 0.0, "base_y": 0.0, "base_z": 0.81, "base_roll": 0.0,
                     "base_yaw": 0.0}                     # legs + base (full-body emulator), stand pose by default
        self.executed: list[dict] = []      # every trajectory actually sent (post safety)
        self.events: list[dict] = []
        self.stops = 0
        self.recorder: ClipRecorder | None = None
        self.walk_enabled, self.confirm_walk = None, True      # None = unknown / not available until confirmed
        self._fault = None
        self._task = None

    @property
    def running(self) -> bool:
        return self._task is not None and self._task["status"] == "running"

    def set_mode(self, mode: str):
        self.mode = mode

    def execute(self, traj: Clip, clip: Clip, name: str, label: str) -> int:
        if self.running:
            raise RuntimeError("busy")
        task = {"id": len(self.executed) + 1, "name": name, "label": label, "clip": clip, "trajectory": traj,
                "start": self.t, "status": "running", "reason": "", "fault": self._fault}
        self._fault = None
        self.executed.append(task)
        self._task = task
        self.events.append({"type": "task_started", "id": task["id"], "t": self.t})
        return task["id"]

    def _pose_at(self, task, tau):
        q = task["trajectory"].sample(min(tau, task["trajectory"].duration))
        return dict(zip(task["trajectory"].joint_names, map(float, q)))

    def advance(self, dt: float):
        self.t += dt
        task = self._task
        if task is None or task["status"] != "running":
            return
        tau = self.t - task["start"]
        dur = task["trajectory"].duration
        if task["fault"] and tau >= task["fault"][1] * dur:
            self.joints = self._pose_at(task, task["fault"][1] * dur)
            self._finish(task, "failed", task["fault"][0])
        elif tau >= dur:
            self.joints = self._pose_at(task, dur)
            self._finish(task, "done", "done")

    def run_until_idle(self, max_s: float = 120.0, dt: float = 0.05):
        t_end = self.t + max_s
        while self.running and self.t < t_end:
            self.advance(dt)

    def stop(self):
        self.stops += 1
        task = self._task
        if task is not None and task["status"] == "running":
            self.joints = self._pose_at(task, self.t - task["start"])
            self._finish(task, "cancelled", "stopped")
        if self.recorder is not None:
            self.recorder = None
        self.events.append({"type": "stopped", "t": self.t})

    def _finish(self, task, status, reason):
        task["status"], task["reason"] = status, reason
        self.events.append({"type": "task_finished", "id": task["id"], "status": status, "reason": reason, "t": self.t})

    def set_walk(self, on: bool) -> bool:
        """Walking on / off; confirm_walk False simulates a robot that does not confirm."""
        if self.confirm_walk:
            self.walk_enabled = bool(on)
        return self.confirm_walk and self.walk_enabled == bool(on)

    def inject_fault(self, reason: str, at_fraction: float = 0.5):
        self._fault = (reason, at_fraction)

    # camera / teach
    def start_recording(self):
        from humanoid_safety.full_body_clip import FULL_BODY_JOINTS
        self.recorder = ClipRecorder(list(FULL_BODY_JOINTS))

    def feed_camera(self, t: float, joints: dict):
        """Camera stream: upper-body joints move the robot; with the full-body emulator also legs + base channels."""
        if self.mode not in ("camera", "teach"):
            return
        from humanoid_safety.full_body_clip import FULL_BODY_JOINTS
        self.joints.update({k: float(v) for k, v in joints.items() if k in self.joints})
        self.body.update({k: float(v) for k, v in joints.items() if k in FULL_BODY_JOINTS and k not in self.joints})
        if self.recorder is not None:
            self.recorder.add(t, {**self.body, **self.joints})
