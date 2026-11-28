#!/usr/bin/env python3
"""Probe for scripts/walk_hand_check.sh: hand grip + KINEMATIC walking MVP, end to end, with a SYNTHETIC HMN1 stream.

Run inside the container with the stack up (sim.launch.py kinematic_walk:=true, flags camera_mode,
camera_hand_grip, camera_walk_kinematic on):
    python3 scripts/walk_hand_probe.py OUT.json [--gazebo]
A sender thread sends HMN1 frames (synthetic pose + image anchor + hands) to udp/9871 at 30 fps -> landmark_bridge ->
teleop_node (grip) / walk_node (intent) -> safety_node (/humanoid/base/cmd_vel) -> kinematic_base_node
(/humanoid/base/pose, Gazebo set_pose). Thresholds: docs/walk_hand_thresholds.yaml (pre-registered).
Phases: calibrate, neutral, step left, step forward, stop mid-step, resume + hand grip / hold, sender dies mid-step.
Timing is wall clock; distances are compared with max_speed x step_s, so a real-time factor < 1 shows up as shorter
distances (the RTF from /clock is recorded).
"""
from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseStamped, TwistStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, String

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/humanoid_teleop/test"), str(ROOT / "src/humanoid_teleop"), str(ROOT / "src/humanoid_common")]
import synthetic_poses as sp  # noqa: E402
from humanoid_teleop.bridge import protocol as P  # noqa: E402

TH = yaml.safe_load((ROOT / "docs/walk_hand_thresholds.yaml").read_text())
WALK = yaml.safe_load((ROOT / "src/humanoid_teleop/config/walk.yaml").read_text())
VMAX = yaml.safe_load((ROOT / "src/humanoid_safety/config/safety.yaml").read_text())["walk"]["max_speed"]
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
X0, Y0, T0 = 0.889, 0.62, 0.30


class Sender(threading.Thread):
    """30 fps HMN1 frames; .dx (torso lengths, + = operator's left), .scale, .curl {side: c | None}, .on."""

    def __init__(self, port=9871):
        super().__init__(daemon=True)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.dest = ("127.0.0.1", port)
        self.dx, self.scale, self.curl, self.on, self.alive = 0.0, 1.0, {"left": None, "right": None}, True, True
        self.session, self.seq, self.sent = 0x5EED, 0, 0
        self.pose = sp.make_pose()                    # settable: the synthetic operator's world landmarks
        self.vis = np.ones(33)                        # settable: per-landmark visibility
        self.dy = 0.0                                 # settable: hip height in the image (image heights, + = down)

    def run(self):
        while self.alive:
            pose = self.pose
            t = time.time()
            if self.on:
                self.seq += 1
                hands = {s: (None if c is None else sp.make_hand(s, curl=c)) for s, c in self.curl.items()}
                f = P.LandmarkFrame(self.session, self.seq, t, time.time(), 5.0, pose, self.vis, hands,
                                    anchor=np.array([X0 + self.dx * T0, Y0 + self.dy, T0 * self.scale, 0.99]))
                self.sock.sendto(P.encode(f), self.dest)
                self.sent += 1
            time.sleep(max(0.0, 1 / 30 - (time.time() - t)))


class Probe(Node):
    def __init__(self, gazebo):
        super().__init__("walk_hand_probe")
        self.lock = threading.Lock()
        self.cmd, self.base, self.grip, self.states, self.clock, self.gz = [], [], [], [], [], []
        self.mode = None
        self.create_subscription(TwistStamped, "/humanoid/base/cmd_vel", self._cmd, 100)
        self.create_subscription(PoseStamped, "/humanoid/base/pose", self._base, 100)
        self.create_subscription(JointState, "/humanoid/teleop/hand_grip", self._grip, 100)
        self.create_subscription(String, "/humanoid/walk/state", lambda m: self._add(self.states, m.data), 100)
        self.create_subscription(String, "/humanoid/mode", lambda m: setattr(self, "mode", m.data), LATCHED)
        self.create_subscription(Clock, "/clock", lambda m: self._add(self.clock, m.clock.sec + m.clock.nanosec * 1e-9), 10)
        self.p_mode = self.create_publisher(String, "/humanoid/mode_request", 10)
        self.p_stop = self.create_publisher(Empty, "/humanoid/stop", 10)
        if gazebo:
            from gz.msgs10.pose_v_pb2 import Pose_V
            from gz.transport13 import Node as GzNode
            self.gzn = GzNode()
            self.gzn.subscribe(Pose_V, "/world/kinematic_walk/pose/info", self._gz)

    def _add(self, lst, v):
        with self.lock:
            lst.append((time.time(), v))

    def _cmd(self, m):
        self._add(self.cmd, (m.twist.linear.x, m.twist.linear.y, m.twist.angular.z))

    def _base(self, m):
        self._add(self.base, (m.pose.position.x, m.pose.position.y))

    def _grip(self, m):
        self._add(self.grip, dict(zip(m.name, m.position)))

    def _gz(self, msg):
        for p in msg.pose:
            if p.name == "g1_plus":
                self._add(self.gz, (p.position.x, p.position.y))

    def snap(self, lst, t0=None, t1=None):
        with self.lock:
            return [(t, v) for t, v in lst if (t0 is None or t >= t0) and (t1 is None or t <= t1)]

    def latest(self, lst):
        with self.lock:
            return lst[-1][1] if lst else None

    def set_mode(self, mode, timeout=15.0):
        end = time.time() + timeout
        while time.time() < end:
            self.p_mode.publish(String(data=mode))
            t = time.time()
            while time.time() - t < 1.0:
                if self.mode == mode:
                    return True
                time.sleep(0.02)
        return False


def displacement(samples):
    if len(samples) < 2:
        return None
    a, b = np.array(samples[0][1]), np.array(samples[-1][1])
    return (b - a).tolist()


def main():
    out_path, gazebo = sys.argv[1], "--gazebo" in sys.argv
    rclpy.init()
    n = Probe(gazebo)
    threading.Thread(target=rclpy.spin, args=(n,), daemon=True).start()
    snd = Sender()
    snd.start()
    res, checks = {"gazebo": gazebo, "thresholds": TH, "max_speed": VMAX, "walk_config": WALK}, {}

    def check(name, ok, value):
        checks[name] = {"pass": bool(ok), "value": value}
        print(f"{'PASS' if ok else 'FAIL'} {name}: {value}", flush=True)

    end = time.time() + 60
    while time.time() < end and not (n.latest(n.states) and n.latest(n.cmd) is not None and n.latest(n.base)):
        time.sleep(0.2)
    res["stack_seen"] = {"walk_state": n.latest(n.states), "cmd": n.latest(n.cmd) is not None, "base": n.latest(n.base) is not None}
    check("mode_camera", n.set_mode("camera"), n.mode)

    # 1 calibrate (neutral), hands absent
    time.sleep(TH["calib_s"])
    check("calibrated", n.latest(n.states) == "active", n.latest(n.states))

    # 2 neutral
    t0 = time.time()
    time.sleep(TH["neutral_s"])
    d = displacement(n.snap(n.base, t0))
    check("neutral_drift", d is not None and np.hypot(*d) < TH["neutral_max_drift_m"], d)

    def step(name, axis, **kw):
        for k, v in kw.items():
            setattr(snd, k, v)
        t0 = time.time()
        time.sleep(TH["step_s"])
        d = displacement(n.snap(n.base, t0))
        snd.dx, snd.scale = 0.0, 1.0
        vm = VMAX["vy_m_s"] if axis == 1 else VMAX["vx_m_s"]
        need = TH["step_min_fraction_of_max"] * vm * TH["step_s"]
        ok = d is not None and d[axis] >= need and abs(d[1 - axis]) < TH["step_max_cross_m"]
        check(name, ok, {"d_xy": d, "need": need})
        time.sleep(2.0)                                              # back at neutral: let it stop

    step("step_left", 1, dx=2 * WALK["full_scale_lat"])
    step("step_forward", 0, scale=1 + 2 * WALK["full_scale_fwd"])

    # 5 stop mid-step
    snd.dx = 2 * WALK["full_scale_lat"]
    time.sleep(1.5)
    t_stop = time.time()
    n.p_stop.publish(Empty())
    time.sleep(TH["stop_hold_window_s"][1] + 0.2)
    after = n.snap(n.cmd, t_stop)
    nonzero = [t for t, v in after if any(abs(x) > 1e-9 for x in v)]
    zero_at = next((t - t_stop for t, v in after if all(abs(x) < 1e-9 for x in v)
                    and not [u for u in nonzero if u > t]), None)
    check("stop_zero", zero_at is not None and zero_at <= TH["stop_zero_within_s"],
          {"zero_after_s": zero_at, "nonzero_after_stop": len(nonzero)})
    w0, w1 = (t_stop + x for x in TH["stop_hold_window_s"])
    src = n.gz if gazebo else n.base
    d = displacement(n.snap(src, w0, w1))
    check("stop_hold", d is not None and np.hypot(*d) < TH["stop_hold_max_m"], {"source": "gazebo" if gazebo else "base", "d": d})
    snd.dx = 0.0

    # 6 resume (a mode message in a later tick) + hand grip / hold
    check("resume_mode", n.set_mode("idle") and n.set_mode("camera"), n.mode)
    snd.curl = {"left": 1.0, "right": 0.0}
    time.sleep(2.0)
    g = n.snap(n.grip, time.time() - 1.0)
    gl = [v.get("left_hand_grip") for _, v in g if "left_hand_grip" in v]
    gr = [v.get("right_hand_grip") for _, v in g if "right_hand_grip" in v]
    check("grip_sides", bool(gl) and bool(gr) and min(gl) > TH["grip_fist_min"] and max(gr) < TH["grip_open_max"],
          {"left_min": min(gl) if gl else None, "right_max": max(gr) if gr else None, "n": len(g)})
    last = (gl[-1] if gl else None, gr[-1] if gr else None)
    snd.curl = {"left": None, "right": None}
    t_h = time.time()
    time.sleep(2.0)
    g = n.snap(n.grip, t_h + 0.2)
    dev = [max(abs(v["left_hand_grip"] - last[0]), abs(v["right_hand_grip"] - last[1])) for _, v in g
           if "left_hand_grip" in v and "right_hand_grip" in v] if None not in last else []
    check("grip_hold", bool(dev) and max(dev) < TH["grip_hold_tolerance"], {"max_dev": max(dev) if dev else None, "n": len(g)})

    # 7 sender dies mid-step
    snd.dx = 2 * WALK["full_scale_lat"]
    time.sleep(1.5)
    moving = n.latest(n.cmd)
    t_off = time.time()
    snd.on = False
    time.sleep(1.5)
    after = n.snap(n.cmd, t_off)
    nonzero = [t for t, v in after if any(abs(x) > 1e-9 for x in v)]
    zero_at = next((t - t_off for t, v in after if all(abs(x) < 1e-9 for x in v) and not [u for u in nonzero if u > t]), None)
    check("lost_zero", moving is not None and any(abs(x) > 0 for x in moving) and zero_at is not None
          and zero_at <= TH["lost_zero_within_s"], {"moving_before": moving, "zero_after_s": zero_at})

    # Gazebo pose vs kinematic base pose
    if gazebo:
        base, gz = n.snap(n.base), n.snap(n.gz)
        errs = []
        if base and gz:
            tg = np.array([t for t, _ in gz])
            for t, b in base[::10]:
                k = int(np.searchsorted(tg, t))
                if 0 < k < len(gz):
                    errs.append(float(np.hypot(*(np.array(gz[k][1]) - np.array(b)))))
        med = float(np.median(errs)) if errs else None
        check("gz_vs_base", med is not None and med < TH["gz_vs_base_max_m"],
              {"median_m": med, "p95_m": float(np.percentile(errs, 95)) if errs else None, "n": len(errs)})
    clk = n.snap(n.clock)
    if len(clk) > 10:
        res["rtf"] = (clk[-1][1] - clk[0][1]) / (clk[-1][0] - clk[0][0])
    res["frames_sent"] = snd.sent
    res["checks"] = checks
    res["verdict"] = "PASS" if all(c["pass"] for c in checks.values()) else "FAIL"
    snd.alive = False
    Path(out_path).write_text(json.dumps(res, indent=1, default=float))
    print(f"{res['verdict']} walk_hand ({sum(c['pass'] for c in checks.values())}/{len(checks)}), rtf {res.get('rtf')}", flush=True)
    sys.stdout.flush()
    os._exit(0 if res["verdict"] == "PASS" else 1)     # no rclpy teardown under a live spin thread (it aborts)


if __name__ == "__main__":
    main()
