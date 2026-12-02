#!/usr/bin/env python3
"""Webcam dry run probe (version A; not a judged run). Runs next to scripts/rl_webcam_dryrun.sh's launch:
  - asks for camera mode once the stack is up;
  - LEG CALIBRATION: did teleop calibrate the legs (first /humanoid/legs/target) and when; plus, on the SAME frames, the
    raw leg-angle spread per 1 s window with teleop's own code (prepare_pose -> operator_pelvis_frame -> LegFollower._raw),
    against the calibration limit legs.calib_max_spread_rad (why it does or does not calibrate);
  - leg / hip visibility, frame rate, policy status, gate stats, fallback events;
  - near the end sends ONE stop (the stop path with a real operator) and keeps recording 10 s.
Prints a status line every 2 s (for the operator on camera) and writes OUT.json.
  python3 scripts/rl_webcam_probe.py OUT.json DURATION_S"""
import json
import os
import sys
import threading
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, String

from humanoid_interfaces.msg import HumanPose
from humanoid_rl.live import topics as T
from humanoid_teleop.pose_input import prepare_pose
from humanoid_teleop.retarget.landmarks import mp_to_robot
from humanoid_teleop.retarget.legs import LEG_JOINTS, LegFollower, load_legs_config
from humanoid_teleop.retarget.pelvis import operator_pelvis_frame

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
LEG_LM = (23, 24, 25, 26, 27, 28, 29, 30, 31, 32)          # hips, knees, ankles, heels, foot tips


class Probe(Node):
    def __init__(self):
        super().__init__("rl_webcam_probe")
        self.lock = threading.Lock()
        self.cfg = load_legs_config()
        self.lf = LegFollower(self.cfg)
        self.frames, self.vis, self.raw = 0, deque(maxlen=100000), deque(maxlen=100000)    # raw: (t, 12 leg angles)
        self.t_first, self.t_calib, self.mode, self.status, self.stats = None, None, None, Counter(), None
        self.create_subscription(HumanPose, "/humanoid/human_pose", self._on_pose, 20)
        self.create_subscription(JointState, "/humanoid/legs/target", self._on_legs, 5)
        self.create_subscription(String, "/humanoid/mode", lambda m: setattr(self, "mode", m.data), LATCHED)
        self.create_subscription(String, T.RL_STATUS, lambda m: self.status.update([json.loads(m.data)["status"]]), 200)
        self.create_subscription(String, "/humanoid/safety/stream_stats", lambda m: setattr(self, "stats", json.loads(m.data)), 5)
        self.clock = deque(maxlen=200000)                       # (wall, sim) from Gazebo /clock -> RTF
        self.create_subscription(Clock, "/clock", lambda m: self.clock.append((time.time(), m.clock.sec + m.clock.nanosec * 1e-9)), 10)
        self.p_mode = self.create_publisher(String, "/humanoid/mode_request", 10)
        self.p_stop = self.create_publisher(Empty, "/humanoid/stop", 10)

    def _on_legs(self, _):
        if self.t_calib is None:
            self.t_calib = time.time()

    def _on_pose(self, m):
        t = time.time()
        with self.lock:
            self.frames += 1
            self.t_first = self.t_first or t
            if not m.valid or not m.has_pose or len(m.pose_world) != 33:
                return
            vis = np.array(m.pose_visibility, float)
            self.vis.append(float(np.mean(vis[list(LEG_LM)] >= self.cfg.min_visibility)))
            pose = np.array([[p.x, p.y, p.z] for p in m.pose_world], float)
            prep = prepare_pose(pose, vis, None, m.mirrored, False)
            if prep is None:
                return
            p, v, _ = prep
            Rp = operator_pelvis_frame(mp_to_robot(np.asarray(p, float)))
            if Rp is None:
                return
            raw = self.lf._raw(p, v, Rp)
            if len(raw) == 2:
                q = {**raw["left"], **raw["right"]}
                self.raw.append((t, np.array([q[n] for n in LEG_JOINTS])))


def spread_windows(raw, win=1.0):
    """Max-over-joints peak-to-peak of the raw leg angles in consecutive `win` s windows."""
    out, i = [], 0
    while i < len(raw):
        t0 = raw[i][0]
        j = i
        while j < len(raw) and raw[j][0] - t0 < win:
            j += 1
        if j - i >= 5:
            a = np.array([x[1] for x in raw[i:j]])
            out.append(float(np.ptp(a, axis=0).max()))
        i = j
    return out


def main():
    out, dur = Path(sys.argv[1]), float(sys.argv[2])
    rclpy.init()
    n = Probe()
    threading.Thread(target=rclpy.spin, args=(n,), daemon=True).start()
    t0 = time.time()
    end = t0 + 20
    while time.time() < end and n.mode != "camera":
        n.p_mode.publish(String(data="camera"))
        time.sleep(0.5)
    t_stop = None
    while time.time() - t0 < dur:
        time.sleep(2.0)
        with n.lock:
            sp = spread_windows(list(n.raw)[-200:])
            vis = np.mean(list(n.vis)[-60:]) if n.vis else 0.0
            fps = n.frames / max(1e-9, time.time() - (n.t_first or time.time())) if n.t_first else 0.0
        cal = f"CALIBRATED at {n.t_calib - t0:.1f} s" if n.t_calib else "NOT calibrated yet"
        print(f"[{time.time() - t0:5.1f} s] frames {n.frames} ({fps:.0f} fps) legs visible {vis:.0%} | leg spread last 1 s "
              f"{(sp[-1] if sp else float('nan')):.3f} rad (limit {n.cfg.calib_max_spread_rad}) | {cal} | mode {n.mode} "
              f"| policy {dict(n.status)}", flush=True)
        if t_stop is None and time.time() - t0 > dur - 12:
            n.p_stop.publish(Empty())
            t_stop = time.time()
            print("STOP sent", flush=True)
    with n.lock:
        sp = spread_windows(list(n.raw))
        vis = list(n.vis)
    ck = list(n.clock)
    rtf = (ck[-1][1] - ck[0][1]) / max(1e-9, ck[-1][0] - ck[0][0]) if len(ck) > 1 else None
    res = {"diagnostic": "webcam dry run (not a judged run)", "rtf": rtf, "duration_s": time.time() - t0, "frames": n.frames,
           "leg_calibration": {"calibrated": n.t_calib is not None,
                               "t_s": None if n.t_calib is None else n.t_calib - t0,
                               "limit_rad": n.cfg.calib_max_spread_rad, "window_s": n.cfg.calib_s,
                               "spread_1s_windows": {"n": len(sp), "min": min(sp) if sp else None,
                                                     "p50": float(np.median(sp)) if sp else None,
                                                     "frac_under_limit": float(np.mean(np.array(sp) <= n.cfg.calib_max_spread_rad)) if sp else None}},
           "legs_visible_frac_mean": float(np.mean(vis)) if vis else None,
           "policy_status": dict(n.status), "stream_stats": n.stats,
           "stop_sent_at_s": None if t_stop is None else t_stop - t0}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["leg_calibration"], indent=1, default=float), flush=True)
    print(f"RTF {rtf}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
