#!/usr/bin/env python3
"""Probe for scripts/rl_display_check.sh: version A DISPLAY CHECK (MuJoCo physics, Gazebo renders). Runs inside the ROS
container. Thresholds: display_check in src/humanoid_rl/eval/live_mock_thresholds.yaml (pre-registered 9f4e9cf).
Session (wall clock, fixed before the first run): mode camera; 0-10 s no operator (policy stands); 10-40 s a SYNTHETIC
operator stream at 50 Hz (slow arm raise 0.2 Hz, neck yaw / pitch sines 0.2 Hz, base pose request constant: no webcam);
40 s /humanoid/stop; 40-50 s after the stop. Compares Gazebo (/joint_states, model pose) with the MuJoCo state it was
sent (RL_SIM_JOINTS / RL_SIM_ODOM), checks the caption, the neck commands and the real-time factor.
    python3 scripts/rl_display_probe.py OUT.json"""
from __future__ import annotations

import json
import math
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, String
from trajectory_msgs.msg import JointTrajectory

ROOT = Path(__file__).resolve().parents[1]
from humanoid_common.kinematics import URDFModel  # noqa: E402
from humanoid_common.paths import G1PL_URDF  # noqa: E402
from humanoid_rl.live import display_metrics as M  # noqa: E402
from humanoid_rl.runtime.obs_layout import NECK_JOINTS, STOCK_G1_JOINTS  # noqa: E402
from humanoid_safety.config import load_safety_config  # noqa: E402
from humanoid_safety.rl_display import CAPTION, DISPLAY_CAPTION  # noqa: E402
from humanoid_safety.rl_gate import RL_SIM_JOINTS, RL_SIM_ODOM, RL_STATUS, rl_limits  # noqa: E402

TH = yaml.safe_load((ROOT / "src/humanoid_rl/eval/live_mock_thresholds.yaml").read_text())["display_check"]
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
UPPER_OP = ["left_shoulder_pitch_joint", "right_shoulder_pitch_joint", "left_elbow_joint", "right_elbow_joint"]


class Probe(Node):
    def __init__(self):
        super().__init__("rl_display_probe")
        self.lock = threading.Lock()
        self.gz_js, self.mj_js, self.gz_pose, self.mj_pose, self.neck, self.clock = [], [], [], [], [], []
        self.caption, self.mode, self.status, self.stats = None, None, Counter(), None
        self.create_subscription(JointState, "/joint_states", lambda m: self._add(self.gz_js, dict(zip(m.name, m.position))), 200)
        self.create_subscription(JointState, RL_SIM_JOINTS, lambda m: self._add(self.mj_js, dict(zip(m.name, m.position))), 200)
        self.create_subscription(Odometry, RL_SIM_ODOM, self._odom, 200)
        self.create_subscription(JointTrajectory, "/upper_body_trajectory_controller/joint_trajectory", self._traj, 200)
        self.create_subscription(Clock, "/clock", lambda m: self._add(self.clock, m.clock.sec + m.clock.nanosec * 1e-9), 50)
        self.create_subscription(String, DISPLAY_CAPTION, lambda m: setattr(self, "caption", m.data), LATCHED)
        self.create_subscription(String, "/humanoid/mode", lambda m: setattr(self, "mode", m.data), LATCHED)
        self.create_subscription(String, RL_STATUS, lambda m: self.status.update([json.loads(m.data)["status"]]), 50)
        self.create_subscription(String, "/humanoid/safety/stream_stats", lambda m: setattr(self, "stats", json.loads(m.data)), 5)
        self.p_mode = self.create_publisher(String, "/humanoid/mode_request", 10)
        self.p_op = self.create_publisher(JointState, "/humanoid/teleop/target", 10)
        self.p_base = self.create_publisher(PoseStamped, "/humanoid/base/pose_request", 10)
        self.p_stop = self.create_publisher(Empty, "/humanoid/stop", 10)
        from gz.msgs10.pose_v_pb2 import Pose_V
        from gz.transport13 import Node as GzNode
        self.gzn = GzNode()
        self.gzn.subscribe(Pose_V, "/world/kinematic_walk/pose/info", self._gz)

    def _add(self, lst, v):
        with self.lock:
            lst.append((time.time(), v))

    def _odom(self, m):
        p = m.pose.pose.position
        self._add(self.mj_pose, (p.x, p.y, p.z))

    def _gz(self, msg):
        for p in msg.pose:
            if p.name == "g1_plus":
                self._add(self.gz_pose, (p.position.x, p.position.y, p.position.z))

    def _traj(self, m):
        if m.points:
            q = dict(zip(m.joint_names, m.points[0].positions))
            self._add(self.neck, {n: q[n] for n in NECK_JOINTS if n in q})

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


def replay(node, path):
    """DIAGNOSTIC (REPLAY=... in rl_display_check.sh): publish a recorded MuJoCo state stream (scripts/rl_record_stream.py)
    as the sim node would, at 50 Hz wall, last frame held; no policy / sim node runs."""
    import numpy as np
    d = np.load(path)
    names = [str(x) for x in d["names"]]
    pj = node.create_publisher(JointState, RL_SIM_JOINTS, 5)
    po = node.create_publisher(Odometry, RL_SIM_ODOM, 5)
    i, n, t_next = 0, len(d["t"]), time.time()
    while True:
        k = min(i, n - 1)
        js = JointState(name=names, position=[float(x) for x in d["q"][k]], velocity=[float(x) for x in d["qd"][k]])
        js.header.stamp = node.get_clock().now().to_msg()
        pj.publish(js)
        od = Odometry()
        od.header.stamp, od.header.frame_id, od.child_frame_id = js.header.stamp, "world", "pelvis"
        p, q = d["pos"][k], d["quat"][k]
        od.pose.pose.position.x, od.pose.pose.position.y, od.pose.pose.position.z = (float(v) for v in p)
        o = od.pose.pose.orientation
        o.w, o.x, o.y, o.z = (float(v) for v in q)
        po.publish(od)
        i += 1
        t_next += 0.02
        time.sleep(max(0.0, t_next - time.time()))


def main():
    out = Path(sys.argv[1])
    rclpy.init()
    n = Probe()
    threading.Thread(target=rclpy.spin, args=(n,), daemon=True).start()
    if len(sys.argv) > 2:
        threading.Thread(target=replay, args=(n, sys.argv[2]), daemon=True).start()
    log = []
    end = time.time() + 60
    while time.time() < end and not (n.mj_js and n.gz_js and n.gz_pose):
        time.sleep(0.5)
    log.append(f"stack up: mujoco {bool(n.mj_js)} gazebo joints {bool(n.gz_js)} gazebo pose {bool(n.gz_pose)}")
    end = time.time() + 15
    while time.time() < end and n.mode != "camera":
        n.p_mode.publish(String(data="camera"))
        time.sleep(0.5)
    log.append(f"mode {n.mode}")
    t0 = time.time()
    time.sleep(10.0)                                           # stand, no operator
    while time.time() - t0 < 40.0:                             # synthetic operator at 50 Hz
        n.operator(time.time() - t0 - 10.0)
        time.sleep(0.02)
    n.p_stop.publish(Empty())
    t_stop = time.time()
    time.sleep(10.0)
    t1 = time.time()
    with n.lock:
        gz_js = [s for s in n.gz_js if t0 <= s[0] <= t1]
        gz_pose = [s for s in n.gz_pose if t0 <= s[0] <= t1]
        mj_js, mj_pose, neck, clock = list(n.mj_js), list(n.mj_pose), [s for s in n.neck if t0 <= s[0] <= t1], \
            [s for s in n.clock if t0 <= s[0] <= t1]
    nlim, ncap = rl_limits(load_safety_config(), URDFModel(G1PL_URDF), list(NECK_JOINTS))
    m = dict(caption_ok=n.caption == CAPTION, joint_err=M.joint_errors(gz_js, mj_js, list(STOCK_G1_JOINTS)),
             base_err=M.base_errors(gz_pose, mj_pose), neck_violations=M.neck_violations(neck, nlim, ncap, 50.0),
             rtf=M.rtf(clock))
    r = M.judge(TH, m)
    res = {"verdict": r.pop("verdict"), "checks": r, "log": log, "policy_status": dict(n.status), "stream_stats": n.stats,
           "caption": n.caption, "n": {"gz_js": len(gz_js), "mj_js": len(mj_js), "gz_pose": len(gz_pose), "neck_cmds": len(neck)},
           "stop_at_s": t_stop - t0,
           "not_tested": ["webcam / MediaPipe (synthetic operator stream)", "a walking reference (base pose constant)",
                          "the Gazebo GUI caption overlay (the caption is published on a topic; no on-screen check)"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float))
    for k, v in r.items():
        print(("PASS " if v["pass"] else "FAIL ") + k, v["value"])
    print(res["verdict"])
    n.destroy_node()
    rclpy.try_shutdown()
    sys.exit(0 if res["verdict"] == "DISPLAY PASS" else 1)


if __name__ == "__main__":
    main()
