#!/usr/bin/env python3
"""Day-1 diagnostic for 05_builtin_clips (Gazebo tracking). Not a pass/fail check: it only records evidence.

Run inside the sim container with the stack up (like a day-1 step):
    python3 scripts/day1_diag.py OUT.json
Records:
  * the gz_ros_control node's parameters (position_proportional_gain etc.);
  * a ramp on ONE joint through the safety node (/humanoid/cmd/brain): JTC's own controller_state
    (reference vs feedback, on the controller's clock, so no probe-clock artefact) + /joint_states;
  * the same JTC reference / feedback during the built-in "wave" (/humanoid/text).
Summary per run: lag (best shift of feedback vs reference), rms / max |feedback - reference|, how far the joint
actually moved, its peak speed, the final error after the hold.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.node import Node
from builtin_interfaces.msg import Duration
from control_msgs.msg import JointTrajectoryControllerState
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from humanoid_safety.trajectory_filter import UPPER_BODY_JOINTS as J

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
STEP_JOINT = "left_shoulder_roll_joint"          # +: arm out to the left side, clear of the body


class Diag(Node):
    def __init__(self):
        super().__init__("day1_diag")
        self.lock = threading.Lock()
        self.cs = []                                   # (t_ctrl, ref[19], fb[19]) in J order
        self.mode, self.replies = None, []
        self.create_subscription(JointTrajectoryControllerState, "/upper_body_trajectory_controller/controller_state",
                                 self._cs, 100)
        self.create_subscription(String, "/humanoid/mode", lambda m: setattr(self, "mode", m.data), LATCHED)
        self.create_subscription(String, "/humanoid/reply", lambda m: self.replies.append(json.loads(m.data)), 10)
        self.p_mode = self.create_publisher(String, "/humanoid/mode_request", 10)
        self.p_text = self.create_publisher(String, "/humanoid/text", 10)
        self.p_brain = self.create_publisher(JointTrajectory, "/humanoid/cmd/brain", 10)

    def _cs(self, m):
        try:
            idx = [m.joint_names.index(n) for n in J]
        except ValueError:
            return
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        with self.lock:
            self.cs.append((t, [m.reference.positions[i] for i in idx], [m.feedback.positions[i] for i in idx]))

    def series(self, k0):
        with self.lock:
            rows = self.cs[k0:]
        t = np.array([r[0] for r in rows])
        return t, np.array([r[1] for r in rows]), np.array([r[2] for r in rows])

    def wait(self, cond, timeout):
        end = time.time() + timeout
        while time.time() < end:
            if cond():
                return True
            time.sleep(0.02)
        return cond()


def stats(t, ref, fb, j):
    """Lag = shift of feedback that best matches the reference (0..1.5 s), on the controller's own clock."""
    r, f = ref[:, j], fb[:, j]
    if len(t) < 5:
        return {"n": len(t)}
    dt = float(np.median(np.diff(t)))
    best = (np.inf, 0.0)
    for lag in np.arange(0.0, 1.5 + 1e-9, dt):
        m = t - lag >= t[0]
        if m.sum() < 5:
            break
        e = np.sqrt(np.mean((f[m] - np.interp(t[m] - lag, t, r)) ** 2))
        best = min(best, (e, lag))
    e = f - r
    v = np.abs(np.gradient(f, t)) if len(t) > 2 else np.array([0.0])
    return {"n": int(len(t)), "dt_s": dt, "ref_range_deg": float(np.degrees(np.ptp(r))),
            "fb_range_deg": float(np.degrees(np.ptp(f))), "rms_err_deg": float(np.degrees(np.sqrt(np.mean(e ** 2)))),
            "max_err_deg": float(np.degrees(np.abs(e).max())), "final_err_deg": float(np.degrees(abs(e[-1]))),
            "best_lag_s": float(best[1]), "rms_after_lag_deg": float(np.degrees(best[0])),
            "peak_fb_speed_rad_s": float(v.max())}


def main():
    out = {}
    for cmd in (["ros2", "param", "list", "/gz_ros_control"],
                ["ros2", "param", "get", "/gz_ros_control", "position_proportional_gain"],
                ["ros2", "param", "get", "/gz_ros_control", "hold_joints"],
                ["ros2", "param", "get", "/controller_manager", "update_rate"]):
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        out[" ".join(cmd[2:])] = (r.stdout + r.stderr).strip()
    rclpy.init()
    n = Diag()
    threading.Thread(target=rclpy.spin, args=(n,), daemon=True).start()
    if not n.wait(lambda: len(n.cs) > 10, 30):
        out["error"] = "no controller_state"
    end = time.time() + 15
    while n.mode != "command" and time.time() < end:
        n.p_mode.publish(String(data="command"))
        n.wait(lambda: n.mode == "command", 1.0)
    out["mode"] = n.mode
    n.wait(lambda: n.p_brain.get_subscription_count() > 0 and n.p_text.get_subscription_count() > 0, 10)
    j = J.index(STEP_JOINT)

    # ramp 0 -> 0.8 rad in 1.0 s on one joint, hold 2 s, back to 0 in 1.0 s
    msg = JointTrajectory(joint_names=list(J))
    for t, q in ((0.0, 0.0), (1.0, 0.8), (3.0, 0.8), (4.0, 0.0), (5.0, 0.0)):
        p = JointTrajectoryPoint(positions=[q if k == j else 0.0 for k in range(len(J))])
        p.time_from_start = Duration(sec=int(t), nanosec=int((t % 1) * 1e9))
        msg.points.append(p)
    time.sleep(1.0)
    k0 = len(n.cs)
    n.p_brain.publish(msg)
    time.sleep(7.0)
    t, ref, fb = n.series(k0)
    out["ramp"] = {"joint": STEP_JOINT, **stats(t, ref, fb, j),
                   "series": {"t": (t - t[0]).round(4).tolist() if len(t) else [], "ref": ref[:, j].round(5).tolist()
                              if len(t) else [], "fb": fb[:, j].round(5).tolist() if len(t) else []}}

    k0, kr = len(n.cs), len(n.replies)
    n.p_text.publish(String(data="wave"))
    n.wait(lambda: len(n.replies) > kr, 40)
    time.sleep(1.0)
    t, ref, fb = n.series(k0)
    out["wave_reply"] = n.replies[kr] if len(n.replies) > kr else None
    if len(t):
        worst = int(np.argmax(np.ptp(ref, axis=0)))
        out["wave"] = {"joint": J[worst], **stats(t, ref, fb, worst),
                       "per_joint_rms_err_deg": {J[k]: float(np.degrees(np.sqrt(np.mean((fb[:, k] - ref[:, k]) ** 2))))
                                                 for k in range(len(J))}}
    with open(sys.argv[1], "w") as f:
        json.dump(out, f, indent=1)
    print("DIAG", json.dumps({k: v for k, v in out.items() if k not in ("ramp", "wave")}))
    for k in ("ramp", "wave"):
        if k in out:
            print("DIAG", k, json.dumps({a: b for a, b in out[k].items() if a not in ("series", "per_joint_rms_err_deg")}))
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
