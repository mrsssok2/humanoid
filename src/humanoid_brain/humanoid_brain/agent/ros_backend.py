"""Robot backend for the agent over ROS (pure Python; the brain node injects publishers and feeds events).

Same interface as MockRobot. Confirmation rules (no false claims):
  * a task is "done" only when the safety node reports {"id", "status": "done"} (it checks /joint_states
    against the final point); "accepted" marks it started; rejected/aborted -> failed with the reason;
  * no event within duration + confirm_timeout_s -> failed, reason "no confirmation from the safety node".
    That limit runs on `motion_clock`, the clock the robot moves on (the node's ROS clock: sim time in Gazebo,
    where RTF < 1 stretches a clip in wall time), with a wall-clock backstop of wall_backstop_factor x the limit
    so a frozen sim still fails closed;
  * robot.mode changes only when the mode manager confirms (on_mode).
Thread-safe: callbacks arrive on ROS executor threads while the agent waits in its own thread.
"""
from __future__ import annotations

import threading
import time

from ..motion import ClipRecorder
from ..safety import UPPER_BODY_JOINTS


class RosRobot:
    def __init__(self, publish_traj, publish_stop, publish_mode, confirm_timeout_s: float = 3.0, clock=time.monotonic,
                 motion_clock=None, wall_backstop_factor: float = 4.0, publish_walk=None):
        self._pub_traj, self._pub_stop, self._pub_mode = publish_traj, publish_stop, publish_mode
        self._pub_walk, self.walk_enabled = publish_walk, None
        self.raw_legs, self.raw_base = False, False
        self.confirm_timeout_s, self.clock = confirm_timeout_s, clock
        self.motion_clock = motion_clock or clock
        self.wall_backstop_factor = wall_backstop_factor
        self.mode = "idle"
        self.joints = dict.fromkeys(UPPER_BODY_JOINTS, 0.0)
        from humanoid_common.joints import LEG_JOINTS
        self.body = {**dict.fromkeys(LEG_JOINTS, 0.0), "base_x": 0.0, "base_y": 0.0, "base_z": 0.81, "base_roll": 0.0,
                     "base_yaw": 0.0}
        self.executed: list[dict] = []
        self.recorder: ClipRecorder | None = None
        self._rec0 = None
        self.rec_timing = self._empty_timing()     # last recording: frame stamps vs wall vs motion clock (INC-0040)
        self.stops = 0
        self._cv = threading.Condition()
        self._task = None

    @property
    def running(self) -> bool:
        return self._task is not None and self._task["status"] == "running"

    # ---- agent-facing
    def execute(self, traj, clip, name, label) -> int:
        with self._cv:
            task = {"id": len(self.executed) + 1, "name": name, "label": label, "clip": clip, "trajectory": traj,
                    "start": self.clock(), "status": "running", "reason": "", "started": False}
            self.executed.append(task)
            self._task = task
        self._pub_traj(task["id"], traj)
        return task["id"]

    def run_until_idle(self, max_s: float | None = None):
        task = self._task
        if task is None:
            return
        if max_s is not None:                                  # explicit wall-clock limit
            limit, mclock, backstop = max_s, self.clock, max_s
        else:
            limit = task["trajectory"].duration + self.confirm_timeout_s
            mclock, backstop = self.motion_clock, limit * self.wall_backstop_factor
        deadline, wall_deadline = mclock() + limit, self.clock() + backstop
        with self._cv:
            while task["status"] == "running":
                left = min(deadline - mclock(), wall_deadline - self.clock())
                if left <= 0:
                    task["status"], task["reason"] = "failed", "no confirmation from the safety node"
                    break
                self._cv.wait(timeout=min(left, 0.1))

    def stop(self):
        self.stops += 1
        self._pub_stop()
        with self._cv:
            if self.running:
                self._task["status"], self._task["reason"] = "cancelled", "stopped"
            self.recorder = None
            self._cv.notify_all()

    def set_mode(self, mode: str) -> bool:
        self._pub_mode(mode)
        deadline = self.clock() + self.confirm_timeout_s
        with self._cv:
            while self.mode != mode and self.clock() < deadline:
                self._cv.wait(timeout=0.05)
            return self.mode == mode

    def set_walk(self, on: bool) -> bool:
        """Ask the safety node to turn walking on / off; True only once its latched /humanoid/walk/enabled agrees."""
        if self._pub_walk is None:
            return False
        self._pub_walk(bool(on))
        deadline = self.clock() + self.confirm_timeout_s
        with self._cv:
            while self.walk_enabled != bool(on) and self.clock() < deadline:
                self._cv.wait(timeout=0.05)
            return self.walk_enabled == bool(on)

    def on_walk_enabled(self, on: bool):
        with self._cv:
            self.walk_enabled = bool(on)
            self._cv.notify_all()

    @staticmethod
    def _empty_timing():
        return {"n": 0, "stamp_span_s": 0.0, "wall_span_s": 0.0, "motion_span_s": 0.0, "stamp_per_wall": None}

    def start_recording(self):
        from humanoid_safety.full_body_clip import FULL_BODY_JOINTS
        self.recorder = ClipRecorder(list(FULL_BODY_JOINTS))
        self.rec_timing, self._rec0 = self._empty_timing(), None

    def on_legs(self, joints: dict, raw: bool = False):
        """Leg angles recorded with the upper body in teach mode: the RAW pre-filter ones (/humanoid/legs/raw) when
        teleop sends them, else the filtered targets (/humanoid/legs/target)."""
        if raw:
            self.raw_legs = True
        elif self.raw_legs:
            return
        self.body.update({k: float(v) for k, v in joints.items() if k in self.body})

    def on_base_pose(self, x, y, z, roll, yaw, raw: bool = False):
        """Base pose recorded in teach mode: the USER-side one (/humanoid/base/raw, teleop foot lock on the raw legs)
        when teleop sends it, else the robot's gated pose (/humanoid/base/pose_cmd), which trails the operator."""
        if raw:
            self.raw_base = True
        elif self.raw_base:
            return
        self.body.update(base_x=float(x), base_y=float(y), base_z=float(z), base_roll=float(roll), base_yaw=float(yaw))

    # ---- ROS callbacks
    def on_event(self, ev: dict):
        with self._cv:
            task = next((t for t in self.executed if t["id"] == ev.get("id")), None)
            if task is None or task["status"] != "running":
                return
            st = ev.get("status")
            if st in ("accepted", "started"):
                task["started"] = True
            elif st == "done":
                task["status"], task["started"] = "done", True
            elif st in ("rejected", "aborted", "failed"):
                task["status"], task["reason"] = "failed", str(ev.get("reason") or st)
                task["started"] = task["started"] or st == "aborted"
            elif st == "cancelled":
                task["status"], task["reason"] = "cancelled", str(ev.get("reason") or "cancelled")
            self._cv.notify_all()

    def on_mode(self, mode: str):
        with self._cv:
            self.mode = mode
            self._cv.notify_all()

    def on_joint_state(self, joints: dict):
        self.joints.update({k: float(v) for k, v in joints.items() if k in self.joints})

    def on_camera_joints(self, t: float, joints: dict):
        if self.mode not in ("camera", "teach"):
            return
        self.joints.update({k: float(v) for k, v in joints.items() if k in self.joints})
        if self.recorder is not None and self.recorder.add(t, {**self.body, **self.joints}):
            now = (t, self.clock(), self.motion_clock())
            if self._rec0 is None:
                self._rec0 = now
            st, wa, mo = (b - a for a, b in zip(self._rec0, now))
            self.rec_timing = {"n": self.rec_timing["n"] + 1, "stamp_span_s": st, "wall_span_s": wa, "motion_span_s": mo,
                               "stamp_per_wall": st / wa if wa > 0 else None}

    feed_camera = on_camera_joints
