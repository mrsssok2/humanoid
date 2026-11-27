#!/usr/bin/env python3
"""Live "copy me" session logger (camera mode). Records one labelled window and prints a verdict line.

Run inside the sim container while the stack is up in camera mode and body_cam.py is sending:
    python3 scripts/live_capture.py LABEL SECONDS OUT.json      # LABEL: left | right | wave | free
Measures, for the window:
  * input: HumanPose rate, mirrored frames, has_pose fraction, sender capture->send (same clock: t_send -
    t_capture, includes MediaPipe track_ms), send->ROS receive (CROSS-CLOCK Windows vs container: only
    meaningful if the clocks agree; reported as approximate);
  * pipeline: safety stream_stats target->command p50/p95 (one clock), gate counts;
  * robot: per arm, upper-arm direction in the torso frame from /joint_states via URDF FK (z > 0.3 = raised,
    the same FK as the held-out side tests), its max z and range;
  * tracking: /humanoid/teleop/target vs /joint_states, best lag 0..0.5 s, on the wall clock (what you see).
Verdicts: left -> robot LEFT arm raised (max z > 0.3) and right arm not (max z < 0.0); right -> mirror image;
wave -> one arm raised and its elbow / shoulder-yaw angle swings >= 2 times by > 15 deg.
"""
from __future__ import annotations

import json
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from humanoid_common.kinematics import URDFModel
from humanoid_common.paths import G1PL_URDF
from humanoid_control.metrics import percentiles, tracking_error
from humanoid_interfaces.msg import HumanPose
from humanoid_safety.trajectory_filter import UPPER_BODY_JOINTS as J


class Rec(Node):
    def __init__(self):
        super().__init__("live_capture")
        self.lock = threading.Lock()
        self.poses, self.targets, self.js, self.stats = [], [], [], []
        self.create_subscription(HumanPose, "/humanoid/human_pose", self._pose, 50)
        self.create_subscription(JointState, "/humanoid/teleop/target", self._tgt, 50)
        self.create_subscription(JointState, "/joint_states", self._js, 100)
        self.create_subscription(String, "/humanoid/safety/stream_stats", lambda m: self.stats.append(json.loads(m.data)), 10)

    @staticmethod
    def wall():
        return time.time()

    def _pose(self, m):
        with self.lock:
            self.poses.append((self.wall(), m.t_capture, m.t_send, m.track_ms, m.mirrored, m.has_pose, m.valid,
                               m.has_left_hand, m.has_right_hand))

    def _tgt(self, m):
        d = dict(zip(m.name, m.position))
        with self.lock:
            self.targets.append((self.wall(), [d.get(n, np.nan) for n in J]))

    def _js(self, m):
        d = dict(zip(m.name, m.position))
        if all(n in d for n in J):
            with self.lock:
                self.js.append((self.wall(), [d[n] for n in J]))


def arm_z(model, q, side):
    ch = model.chain("torso_link", f"{side}_wrist_yaw_link")
    jm = dict(zip(J, q))
    fr = ch.fk(np.array([jm[n] for n in ch.joint_names]))
    v = fr.joint_origin(f"{side}_elbow_joint") - fr.joint_origin(f"{side}_shoulder_roll_joint")
    return float(v[2] / np.linalg.norm(v))


def swings(x, amp):
    """Number of direction reversals of x with an excursion > amp (rad)."""
    n, ref, d = 0, x[0], 0
    for v in x[1:]:
        if d >= 0 and v < ref - amp:
            n, d, ref = n + (d > 0), -1, v
        elif d <= 0 and v > ref + amp:
            n, d, ref = n + (d < 0), 1, v
        elif (d > 0 and v > ref) or (d < 0 and v < ref):
            ref = v
    return n


def main():
    label, secs, path = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    model = URDFModel(G1PL_URDF)
    rclpy.init()
    r = Rec()
    threading.Thread(target=rclpy.spin, args=(r,), daemon=True).start()
    t0 = time.time()
    time.sleep(secs)
    with r.lock:
        poses, tg, js, stats = list(r.poses), list(r.targets), list(r.js), list(r.stats)
    out = {"label": label, "seconds": secs, "t_start_wall": t0}
    if poses:
        p = np.array([x[:4] for x in poses], float)
        out["input"] = {"frames": len(poses), "fps": len(poses) / secs,
                        "mirrored_frames": int(sum(x[4] for x in poses)),
                        "has_pose_fraction": float(np.mean([x[5] for x in poses])),
                        "valid_fraction": float(np.mean([x[6] for x in poses])),
                        "capture_to_send_ms": percentiles(1e3 * (p[:, 2] - p[:, 1])),
                        "track_ms": percentiles(p[:, 3]),
                        "send_to_ros_rx_ms_cross_clock": percentiles(1e3 * (p[:, 0] - p[:, 2]))}
    else:
        out["input"] = {"frames": 0}
    if stats:
        out["pipeline"] = {"target_to_cmd_ms": stats[-1].get("target_to_cmd_ms"), "gate": stats[-1].get("gate"),
                           "mode": stats[-1].get("mode")}
    verdict, why = "FAIL", "no /joint_states"
    if js:
        t = np.array([x[0] for x in js])
        q = np.array([x[1] for x in js])
        idx = np.linspace(0, len(q) - 1, min(len(q), 400)).astype(int)
        z = {s: np.array([arm_z(model, q[i], s) for i in idx]) for s in ("left", "right")}
        out["robot"] = {s: {"max_z": float(z[s].max()), "min_z": float(z[s].min())} for s in z}
        if tg:
            tt = np.array([x[0] for x in tg])
            qt = np.array([x[1] for x in tg])
            ok = ~np.isnan(qt).any(axis=1)
            if ok.sum() > 5:
                out["tracking_wall_clock"] = tracking_error(tt[ok], qt[ok], t, q, max_lag_s=0.5)
        L, R = out["robot"]["left"]["max_z"], out["robot"]["right"]["max_z"]
        if label == "left":
            verdict = "PASS" if L > 0.3 and R < 0.0 else "FAIL"
            why = f"robot left arm max z {L:+.2f} (need > 0.3), right {R:+.2f} (need < 0)"
        elif label == "right":
            verdict = "PASS" if R > 0.3 and L < 0.0 else "FAIL"
            why = f"robot right arm max z {R:+.2f} (need > 0.3), left {L:+.2f} (need < 0)"
        elif label == "wave":
            side = "left" if L > R else "right"
            k = [J.index(f"{side}_elbow_joint"), J.index(f"{side}_shoulder_yaw_joint"), J.index(f"{side}_shoulder_roll_joint")]
            sw = max(swings(q[:, j], np.radians(15)) for j in k)
            verdict = "PASS" if max(L, R) > 0.3 and sw >= 2 else "FAIL"
            why = f"{side} arm max z {max(L, R):+.2f}, {sw} swings > 15 deg"
        else:
            verdict, why = "INFO", f"left max z {L:+.2f}, right max z {R:+.2f}"
    out["verdict"], out["why"] = verdict, why
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=float)
    inp, pl, tr = out.get("input", {}), out.get("pipeline", {}), out.get("tracking_wall_clock", {})
    print(f"{verdict} {label}: {why}")
    print(f"  input {inp.get('frames', 0)} frames ({inp.get('fps', 0):.1f} fps), mirrored {inp.get('mirrored_frames')}, "
          f"pose {inp.get('has_pose_fraction', 0):.0%}; capture->send p50 {inp.get('capture_to_send_ms', {}).get('p50', float('nan')):.0f} ms, "
          f"send->rx p50 {inp.get('send_to_ros_rx_ms_cross_clock', {}).get('p50', float('nan')):.0f} ms (cross-clock)")
    print(f"  pipeline target->cmd {pl.get('target_to_cmd_ms')}, gate {pl.get('gate')}; "
          f"tracking rms {tr.get('rms_deg', float('nan')):.2f} deg max {tr.get('max_deg', float('nan')):.1f} lag {tr.get('lag_s', float('nan')):.3f} s")
    r.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
