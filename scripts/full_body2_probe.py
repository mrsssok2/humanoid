#!/usr/bin/env python3
"""Probe for scripts/full_body_check.sh (v2): KINEMATIC full-body emulator with the base from the FEET, pelvis yaw /
roll on the base, waist = chest vs pelvis, jump height. SYNTHETIC HMN1 stream: operator legs from the robot's own FK
(synthetic_legs.legs_for), hips / legs rotated by the operator's pelvis orientation, chest kept still unless twisted.
Judged on the Gazebo model pose and /joint_states (URDF FK); thresholds docs/full_body2_thresholds.yaml (pre-registered).
    python3 scripts/full_body2_probe.py OUT.json [--mock]     # --mock: /humanoid/base/pose instead of Gazebo's pose
"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import String

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src/humanoid_common"), str(ROOT / "src/humanoid_teleop/test")]
import synthetic_poses as sp  # noqa: E402
from synthetic_legs import leg_points, legs_for, make_pose_legs  # noqa: E402
from walk_hand_probe import T0, Sender  # noqa: E402

TH = yaml.safe_load((ROOT / "docs/full_body2_thresholds.yaml").read_text())
FL = yaml.safe_load((ROOT / "src/humanoid_common/config/foot_lock.yaml").read_text())
PC = yaml.safe_load((ROOT / "src/humanoid_teleop/config/pelvis.yaml").read_text())
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
Z0 = FL["stand_z"]
A0 = {s: leg_points({}, s)["ankle"] for s in ("left", "right")}
FLOOR = Z0 + A0["left"][2]
FEET0 = {s: np.array([A0[s][0], A0[s][1], FLOOR]) for s in A0}
LEGIDX = list(range(23, 33))


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def op_pose(q, R=np.eye(3), torso_ypr=(0.0, 0.0, 0.0)):
    """Operator landmarks: legs at q in a pelvis frame rotated by R (hips + legs only), chest from make_pose."""
    p = make_pose_legs(q, base=sp.make_pose(torso_ypr=torso_ypr))
    P = p @ np.linalg.inv(sp.ROBOT_TO_MP).T
    P[LEGIDX] = P[LEGIDX] @ np.asarray(R).T
    return P @ sp.ROBOT_TO_MP.T


def quat_rpy(x, y, z, w):
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, yaw


class Probe(Node):
    def __init__(self, mock=False):
        super().__init__("full_body2_probe")
        self.lock, self.js, self.gz, self.mode = threading.Lock(), [], [], None
        self.create_subscription(JointState, "/joint_states", self._js, 200)
        self.create_subscription(String, "/humanoid/mode", lambda m: setattr(self, "mode", m.data), LATCHED)
        self.p_mode = self.create_publisher(String, "/humanoid/mode_request", 10)
        if mock:
            from geometry_msgs.msg import PoseStamped
            self.create_subscription(PoseStamped, "/humanoid/base/pose", self._base, 100)
        else:
            from gz.msgs10.pose_v_pb2 import Pose_V
            from gz.transport13 import Node as GzNode
            self.gzn = GzNode()
            self.gzn.subscribe(Pose_V, "/world/kinematic_walk/pose/info", self._gz)

    def _base(self, m):
        p, o = m.pose.position, m.pose.orientation
        with self.lock:
            self.gz.append((time.time(), (p.x, p.y, p.z, *quat_rpy(o.x, o.y, o.z, o.w))))

    def _js(self, m):
        with self.lock:
            self.js.append((time.time(), dict(zip(m.name, m.position))))

    def _gz(self, msg):
        for p in msg.pose:
            if p.name == "g1_plus":
                o = p.orientation
                with self.lock:
                    self.gz.append((time.time(), (p.position.x, p.position.y, p.position.z, *quat_rpy(o.x, o.y, o.z, o.w))))

    def snap(self, lst, t0, t1=None):
        with self.lock:
            return [(t, v) for t, v in lst if t >= t0 and (t1 is None or t <= t1)]

    def last(self, lst, secs=0.5):
        s = self.snap(lst, time.time() - secs)
        return s[-1][1] if s else None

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


def play(snd, frames, fps=30.0):
    for f in frames:
        t = time.time()
        snd.pose = f
        time.sleep(max(0.0, 1 / fps - (time.time() - t)))


def main():
    out_path = sys.argv[1]
    rclpy.init()
    n = Probe(mock="--mock" in sys.argv)
    threading.Thread(target=rclpy.spin, args=(n,), daemon=True).start()
    snd = Sender()
    q0, _ = legs_for((0, 0, Z0), 0.0, FEET0)
    snd.pose = op_pose(q0)
    snd.start()
    checks = {}

    def check(name, ok, value):
        checks[name] = {"pass": bool(ok), "value": value}
        print(f"{'PASS' if ok else 'FAIL'} {name}: {value}", flush=True)

    end = time.time() + 90
    while time.time() < end and not (n.last(n.js, 1) and n.last(n.gz, 1)):
        time.sleep(0.5)
    check("stack", bool(n.last(n.js, 1)) and bool(n.last(n.gz, 1)), "joint_states + Gazebo pose")
    check("mode_camera", n.set_mode("camera"), n.mode)
    time.sleep(3.0)

    # hip shake over planted feet (knees bent 4 cm)
    zb = Z0 - 0.04
    qb, _ = legs_for((0, 0, zb), 0.0, FEET0)
    play(snd, [op_pose(qb)] * 45)
    g0 = n.last(n.gz)
    ts = time.time()
    frames = []
    for k in range(int(TH["shake_s"] * 30)):
        pel, yaw = (0.02 * math.sin(k / 3), 0.06 * math.sin(k / 4), zb), 0.15 * math.sin(k / 5)
        q, R = legs_for(pel, yaw, FEET0)
        frames.append(op_pose(q, R))
    play(snd, frames)
    play(snd, [op_pose(qb)] * 60)
    g1 = n.last(n.gz)
    net = math.hypot(g1[0] - g0[0], g1[1] - g0[1])
    from synthetic_legs import CH  # robot leg chains (pelvis frame)
    drift = 0.0
    seqg, seqj = n.snap(n.gz, ts), n.snap(n.js, ts)
    tj = np.array([t for t, _ in seqj])
    feet = {"left": [], "right": []}
    for t, (x, y, z, r, yw) in seqg[::5]:
        k = int(np.searchsorted(tj, t))
        if not (0 < k < len(seqj)):
            continue
        q = seqj[k][1]
        Rw = Rz(yw) @ np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
        for s in feet:
            if all(j in q for j in CH[s].joint_names):
                a = leg_points(q, s)["ankle"]
                feet[s].append(np.array([x, y]) + (Rw @ a)[:2])
    for s, pts in feet.items():
        if pts:
            P = np.array(pts)
            drift = max(drift, float(np.max(np.linalg.norm(P - P.mean(axis=0), axis=1)) * 2))
    check("hip_shake_no_walk", net < TH["shake_max_net_m"] and drift < TH["shake_max_foot_drift_m"],
          {"net_m": net, "foot_drift_m": drift, "n": sum(len(v) for v in feet.values())})

    # step 0.2 m to the operator's left: lead (left) foot swings, weight shift, trail foot follows
    g0 = n.last(n.gz)
    f = {s: FEET0[s].copy() for s in FEET0}
    p = np.array([0.0, 0.0, Z0 - 0.08])
    frames = [op_pose(legs_for(p, 0.0, f)[0])] * 30
    for side in ("left", "right"):
        start = f[side].copy()
        for k in range(1, 16):
            a = k / 15
            h = min(1.0, max(0.0, (a - 0.25) / 0.5))
            h = h * h * (3 - 2 * h)
            f[side] = start + np.array([0.0, 0.2 * h, 0.06 * math.sin(math.pi * a)])
            frames.append(op_pose(legs_for(p, 0.0, f)[0]))
        if side == "left":
            p0 = p.copy()
            for k in range(1, 16):
                p = p0 + np.array([0.0, 0.2, 0.0]) * k / 15
                frames.append(op_pose(legs_for(p, 0.0, f)[0]))
    frames += [frames[-1]] * 60
    play(snd, frames)
    g1 = n.last(n.gz)
    dy, dx = g1[1] - g0[1], g1[0] - g0[0]
    check("step_left_from_feet", abs(dy - 0.2) < TH["step_tol_m"] and abs(dx) < TH["step_tol_m"], {"dx": dx, "dy": dy})

    # jump: straight legs, image hips 0.2 m higher for 0.5 s
    play(snd, [op_pose(q0)] * 45)
    z0 = n.last(n.gz)[2]
    tj0 = time.time()
    snd.dy = -0.2 * T0 / PC["torso_m"]
    time.sleep(0.5)
    snd.dy = 0.0
    time.sleep(0.5)
    zs = [v[2] for t, v in n.snap(n.gz, tj0, tj0 + TH["jump_rise_within_s"])]
    rise = (max(zs) - z0) if zs else None
    check("jump", rise is not None and rise >= TH["jump_min_rise_m"], {"rise_m": rise})
    time.sleep(1.0)

    # twist: shoulders 0.4 rad left vs the hips
    play(snd, [op_pose(q0, torso_ypr=(0.4, 0.0, 0.0))] * int(TH["hold_s"] * 30))
    wy = n.last(n.js).get("waist_yaw_joint")
    check("twist_waist_yaw", wy is not None and wy > TH["twist_min_waist_yaw"], {"waist_yaw": wy})
    play(snd, [op_pose(q0)] * 45)

    # pelvis rolled 0.15 rad (left hip up), chest still
    c, s_ = math.cos(0.15), math.sin(0.15)
    Rx = np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])
    qr, _ = legs_for((0, 0, Z0 - 0.04), 0.0, FEET0)
    play(snd, [op_pose(qr, Rx)] * int(TH["hold_s"] * 30))
    roll = n.last(n.gz)[3]
    check("pelvis_roll_on_base", roll > TH["pelvis_roll_min"], {"gz_roll": roll, "waist_roll": n.last(n.js).get("waist_roll_joint")})

    res = {"thresholds": TH, "checks": checks, "verdict": "PASS" if all(c["pass"] for c in checks.values()) else "FAIL"}
    snd.alive = False
    Path(out_path).write_text(json.dumps(res, indent=1, default=float))
    print(f"{res['verdict']} full_body2 ({sum(c['pass'] for c in checks.values())}/{len(checks)})", flush=True)
    sys.stdout.flush()
    os._exit(0 if res["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
