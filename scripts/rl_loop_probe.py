#!/usr/bin/env python3
"""Version A ROS LOOP DIAGNOSTIC (not a judged run). Runs inside the container next to `sim.launch.py mock:=true
rl_live:=true` (no Gazebo, every node on the wall clock). Measures the real ROS loop sim -> policy -> safety node -> sim:
  - rate of RL_SIM_JOINTS / RL_TARGET / RL_ACTUATOR (Hz) and transport latency (probe receive time - header stamp)
  - per hop, from the header stamps (all nodes share the wall clock):
      policy  = target stamp   - latest state stamp at or before it
      safety  = actuator stamp - latest target stamp at or before it
      sim     = first state stamp after the actuator stamp - actuator stamp
      e2e     = that state stamp - the state the policy used  (in control ticks of 20 ms too)
  - policy / gate status counts, fall
  - after the stop: per joint |q - default| and max |qd| (last 0.5 s) at 1 / 3 / 10 s
Session (wall clock): mode camera; 10 s no operator (stand); 20 s synthetic operator stream (arms + neck, 50 Hz,
constant base pose); stop; 10 s.  python3 scripts/rl_loop_probe.py OUT.json DEFAULTS_JSON"""
import json
import math
import os
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, String

from humanoid_rl.live import topics as T

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def st(m):
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9


class Probe(Node):
    def __init__(self):
        super().__init__("rl_loop_probe")
        self.lock = threading.Lock()
        self.js, self.tg, self.ac = [], [], []
        self.mode, self.status, self.stats = None, Counter(), None
        self.create_subscription(JointState, T.RL_SIM_JOINTS, lambda m: self._add(self.js, m, True), 200)
        self.create_subscription(JointState, T.RL_TARGET, lambda m: self._add(self.tg, m, False), 200)
        self.create_subscription(JointState, T.RL_ACTUATOR, lambda m: self._add(self.ac, m, False), 200)
        self.create_subscription(String, "/humanoid/mode", lambda m: setattr(self, "mode", m.data), LATCHED)
        self.create_subscription(String, T.RL_STATUS, lambda m: self.status.update([json.loads(m.data)["status"]]), 200)
        self.n_teleop, self.n_base = 0, 0
        self.create_subscription(JointState, "/humanoid/teleop/target", lambda m: setattr(self, "n_teleop", self.n_teleop + 1), 50)
        self.create_subscription(PoseStamped, "/humanoid/base/pose_request", lambda m: setattr(self, "n_base", self.n_base + 1), 50)
        self.create_subscription(String, "/humanoid/safety/stream_stats", lambda m: setattr(self, "stats", json.loads(m.data)), 5)
        self.p_mode = self.create_publisher(String, "/humanoid/mode_request", 10)
        self.p_op = self.create_publisher(JointState, "/humanoid/teleop/target", 10)
        self.p_base = self.create_publisher(PoseStamped, "/humanoid/base/pose_request", 10)
        self.p_stop = self.create_publisher(Empty, "/humanoid/stop", 10)

    def _add(self, lst, m, full):
        r = (time.time(), st(m), dict(zip(m.name, m.position)) if full else None,
             dict(zip(m.name, m.velocity)) if full else None)
        with self.lock:
            lst.append(r)

    def operator(self, t):
        s = 0.5 * (1 - math.cos(2 * math.pi * 0.2 * t))
        q = {"left_shoulder_pitch_joint": -0.6 * s, "right_shoulder_pitch_joint": -0.6 * s,
             "left_elbow_joint": 0.3 * s, "right_elbow_joint": 0.3 * s,
             "neck_yaw_joint": 0.3 * math.sin(2 * math.pi * 0.2 * t), "neck_pitch_joint": 0.1 * math.sin(2 * math.pi * 0.2 * t)}
        js = JointState(name=list(q), position=list(q.values()))
        js.header.stamp = self.get_clock().now().to_msg()
        self.p_op.publish(js)
        ps = PoseStamped()
        ps.header.stamp, ps.header.frame_id = js.header.stamp, "walk_odom"
        ps.pose.position.z, ps.pose.orientation.w = 0.78, 1.0
        self.p_base.publish(ps)


def pct(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    return {"p50_ms": float(np.percentile(x, 50) * 1e3), "p95_ms": float(np.percentile(x, 95) * 1e3),
            "max_ms": float(x.max() * 1e3), "n": int(len(x))}


def main():
    out, defaults = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
    names, default = defaults["joints"], np.asarray(defaults["default_pose"], float)
    rclpy.init()
    n = Probe()
    threading.Thread(target=rclpy.spin, args=(n,), daemon=True).start()
    log = []
    end = time.time() + 60
    while time.time() < end and not n.js:
        time.sleep(0.5)
    log.append(f"stack up: mujoco {bool(n.js)}")
    end = time.time() + 15
    while time.time() < end and n.mode != "camera":
        n.p_mode.publish(String(data="camera"))
        time.sleep(0.5)
    log.append(f"mode {n.mode}")
    t0 = time.time()
    time.sleep(10.0)
    while time.time() - t0 < 30.0:
        if not os.environ.get("RL_PROBE_FRONTEND"):      # front-end mode: the operator comes from bridge -> teleop
            n.operator(time.time() - t0 - 10.0)
        time.sleep(0.02)
    n.p_stop.publish(Empty())
    t_stop = time.time()
    time.sleep(10.5)
    t1 = time.time()
    with n.lock:
        js = [r for r in n.js if t0 <= r[0] <= t1]
        tg = [r for r in n.tg if t0 <= r[0] <= t1]
        ac = [r for r in n.ac if t0 <= r[0] <= t1]
    dur = t1 - t0
    js_st, tg_st = np.array([r[1] for r in js]), np.array([r[1] for r in tg])
    hop_pol, hop_saf, hop_sim, e2e = [], [], [], []
    for r in ac:
        A = r[1]
        it = np.searchsorted(tg_st, A, side="right") - 1
        if it < 0:
            continue
        Tt = tg_st[it]
        isrc = np.searchsorted(js_st, Tt, side="right") - 1
        inext = np.searchsorted(js_st, A, side="right")
        if isrc < 0 or inext >= len(js_st):
            continue
        hop_pol.append(Tt - js_st[isrc])
        hop_saf.append(A - Tt)
        hop_sim.append(js_st[inext] - A)
        e2e.append(js_st[inext] - js_st[isrc])
    after = {}
    for m, s in (("1s", 1.0), ("3s", 3.0), ("10s", 10.0)):
        w = [r for r in js if t_stop + s - 0.5 <= r[0] <= t_stop + s]
        if not w:
            continue
        q = np.array([[r[2][j] for j in names] for r in w])
        qd = np.array([[r[3][j] for j in names] for r in w])
        dq = np.abs(q[-1] - default)
        spd = np.abs(qd).max(axis=0)
        after[m] = {"max_dev_rad": float(dq.max()), "worst": names[int(dq.argmax())], "n_over_0.05": int((dq > 0.05).sum()),
                    "over_0.05": {names[i]: round(float(dq[i]), 3) for i in np.flatnonzero(dq > 0.05)},
                    "max_speed_rad_s": float(spd.max()), "speed_worst": names[int(spd.argmax())]}
    e2e_ticks = np.asarray(e2e) / 0.02
    res = {"diagnostic": "not a judged run; ROS loop without Gazebo, wall clock", "log": log, "duration_s": dur,
           "rate_hz": {"sim_joints": len(js) / dur, "policy_target": len(tg) / dur, "actuator_cmd": len(ac) / dur},
           "transport": {"sim_joints": pct([r[0] - r[1] for r in js]), "policy_target": pct([r[0] - r[1] for r in tg]),
                         "actuator_cmd": pct([r[0] - r[1] for r in ac])},
           "hops": {"policy": pct(hop_pol), "safety": pct(hop_saf), "sim": pct(hop_sim), "e2e": pct(e2e)},
           "e2e_ticks": {"p50": float(np.percentile(e2e_ticks, 50)), "p95": float(np.percentile(e2e_ticks, 95)),
                         "max": float(e2e_ticks.max())} if len(e2e_ticks) else None,
           "policy_status": dict(n.status), "frontend": bool(os.environ.get("RL_PROBE_FRONTEND")),
           "operator_msgs": {"teleop_target": n.n_teleop, "base_pose_request": n.n_base}, "stream_stats": n.stats, "after_stop": after, "stop_at_s": t_stop - t0}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("rate_hz", "hops", "e2e_ticks", "policy_status")}, indent=1, default=float))
    sys.stdout.flush()
    os._exit(0)              # the spin thread is a daemon: skip rclpy teardown (it aborts on exit)


if __name__ == "__main__":
    main()
