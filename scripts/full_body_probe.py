#!/usr/bin/env python3
"""Probe for scripts/full_body_check.sh: KINEMATIC full-body emulator, end to end, SYNTHETIC HMN1 stream whose legs are
built from the robot's own FK (src/humanoid_teleop/test/synthetic_legs.py). Judged on /joint_states (URDF FK, pelvis
frame), /humanoid/base/pose and the Gazebo model pose; thresholds docs/full_body_thresholds.yaml (pre-registered).
    python3 scripts/full_body_probe.py OUT.json
Base steps use the pinhole model of body_follow.yaml: 0.3 m to the operator's left = anchor dx 0.3 / torso_m torso
lengths; 0.4 m closer = torso scale d0 / (d0 - 0.4), d0 = torso_m / (2 tan(vfov/2) torso_len0).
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
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, String

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src/humanoid_common"), str(ROOT / "src/humanoid_teleop/test")]
from synthetic_legs import leg_points, legs_q, make_pose_legs  # noqa: E402
from walk_hand_probe import T0, Sender  # noqa: E402
from humanoid_common.joints import LEG_JOINTS, WAIST_JOINTS  # noqa: E402

TH = yaml.safe_load((ROOT / "docs/full_body_thresholds.yaml").read_text())
BF = yaml.safe_load((ROOT / "src/humanoid_teleop/config/body_follow.yaml").read_text())
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
LEFT_LEG = [23, 25, 27, 29, 31]


class Probe(Node):
    def __init__(self):
        super().__init__("full_body_probe")
        self.lock, self.js, self.base, self.gz, self.mode = threading.Lock(), [], [], [], None
        self.create_subscription(JointState, "/joint_states", lambda m: self._add(self.js, dict(zip(m.name, m.position))), 200)
        self.create_subscription(PoseStamped, "/humanoid/base/pose",
                                 lambda m: self._add(self.base, (m.pose.position.x, m.pose.position.y, m.pose.position.z)), 100)
        self.create_subscription(String, "/humanoid/mode", lambda m: setattr(self, "mode", m.data), LATCHED)
        self.p_mode = self.create_publisher(String, "/humanoid/mode_request", 10)
        self.p_stop = self.create_publisher(Empty, "/humanoid/stop", 10)
        from gz.msgs10.pose_v_pb2 import Pose_V
        from gz.transport13 import Node as GzNode
        self.gzn = GzNode()
        self.gzn.subscribe(Pose_V, "/world/kinematic_walk/pose/info", self._gz)

    def _add(self, lst, v):
        with self.lock:
            lst.append((time.time(), v))

    def _gz(self, msg):
        for p in msg.pose:
            if p.name == "g1_plus":
                self._add(self.gz, (p.position.x, p.position.y, p.position.z))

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


def main():
    out_path = sys.argv[1]
    rclpy.init()
    n = Probe()
    threading.Thread(target=rclpy.spin, args=(n,), daemon=True).start()
    snd = Sender()
    snd.pose = make_pose_legs()
    snd.start()
    checks = {}

    def check(name, ok, value):
        checks[name] = {"pass": bool(ok), "value": value}
        print(f"{'PASS' if ok else 'FAIL'} {name}: {value}", flush=True)

    end = time.time() + 90
    while time.time() < end and not (n.last(n.js, 1) and all(j in n.last(n.js, 1) for j in LEG_JOINTS) and n.last(n.gz, 1)):
        time.sleep(0.5)
    check("stack", bool(n.last(n.js, 1)) and bool(n.last(n.gz, 1)), "legs in /joint_states, Gazebo pose")
    check("mode_camera", n.set_mode("camera"), n.mode)
    time.sleep(3.0)
    z_stand = n.last(n.gz)[2]

    def hold(pose, secs=None):
        snd.pose = pose
        time.sleep(secs or TH["hold_s"])
        return n.last(n.js)

    q = hold(make_pose_legs(legs_q(left_hip_pitch=-1.4, left_knee=1.5, left_ankle_pitch=-0.1)))
    L, R = leg_points(q, "left"), leg_points(q, "right")
    other = max(abs(q[j]) for j in LEG_JOINTS if j.startswith("right_"))
    check("knee_lift_left", q["left_knee_joint"] > TH["knee_lift_min_knee_rad"] and L["knee"][2] - R["knee"][2] > TH["knee_lift_min_dz_m"]
          and other < TH["knee_lift_other_max_rad"],
          {"left_knee": q["left_knee_joint"], "knee_dz_m": float(L["knee"][2] - R["knee"][2]), "right_max": other})
    hold(make_pose_legs(), 2.0)

    q = hold(make_pose_legs(legs_q(right_hip_roll=-0.4)))
    dy = float(leg_points(q, "right")["ankle"][1] - leg_points({}, "right")["ankle"][1])
    check("right_leg_out", -dy > TH["side_min_dy_m"], {"right_ankle_dy_m": dy, "right_hip_roll": q["right_hip_roll_joint"]})
    hold(make_pose_legs(), 2.0)

    sq = legs_q(left_hip_pitch=-1.0, left_knee=1.8, left_ankle_pitch=-0.8, right_hip_pitch=-1.0, right_knee=1.8,
                right_ankle_pitch=-0.8)
    q = hold(make_pose_legs(sq))
    z = n.last(n.gz)[2]
    check("squat", min(q["left_knee_joint"], q["right_knee_joint"]) > TH["squat_min_knee_rad"] and z_stand - z > TH["squat_min_drop_m"],
          {"knees": [q["left_knee_joint"], q["right_knee_joint"]], "gz_drop_m": z_stand - z})
    hold(make_pose_legs(), 3.0)

    k = 2 * math.tan(math.radians(BF["vfov_deg"]) / 2)
    d0 = BF["torso_m"] / (k * T0)
    for name, dx, scale, want in (("step_left_0.3m", 0.3 / BF["torso_m"], 1.0, (0.0, 0.3)),
                                  ("step_closer_0.4m", 0.0, d0 / (d0 - 0.4), (0.4, 0.0))):
        snd.dx, snd.scale = dx, scale
        time.sleep(TH["step_s"])
        b = n.last(n.base)
        err = math.hypot(b[0] - want[0], b[1] - want[1])
        check(name, err < TH["step_tol_m"], {"base_xy": b[:2], "want": want, "err_m": err})
        snd.dx, snd.scale = 0.0, 1.0
        time.sleep(TH["step_s"])

    # left-leg landmarks invisible: the robot's left leg holds, the right one still follows
    hold(make_pose_legs(legs_q(left_hip_pitch=-1.0, left_knee=1.2)))
    before = n.last(n.js)
    vis = np.ones(33)
    vis[LEFT_LEG] = 0.1
    snd.vis = vis
    q = hold(make_pose_legs(legs_q(right_hip_pitch=-1.0, right_knee=1.2)))
    dev = max(abs(q[j] - before[j]) for j in LEG_JOINTS if j.startswith("left_"))
    rk = q["right_knee_joint"] - before["right_knee_joint"]
    check("left_leg_invisible_holds", dev < TH["vis_hold_max_rad"] and rk > 0.5, {"left_max_dev": dev, "right_knee_change": rk})
    snd.vis = np.ones(33)
    hold(make_pose_legs(), 2.0)

    # stop mid-motion
    snd.pose = make_pose_legs(legs_q(left_hip_pitch=-1.4, left_knee=1.5))
    time.sleep(0.25)
    ts = time.time()
    n.p_stop.publish(Empty())
    time.sleep(TH["hold_s"])
    seq = n.snap(n.js, ts + 0.5, ts + 1.5)
    spd = 0.0
    for (ta, a), (tb, b) in zip(seq, seq[1:]):
        if tb > ta:
            spd = max(spd, max(abs(b[j] - a[j]) / (tb - ta) for j in LEG_JOINTS))
    worst = None
    for (ta, a), (tb, b) in zip(seq, seq[1:]):
        if tb > ta:
            j = max(LEG_JOINTS, key=lambda j: abs(b[j] - a[j]) / (tb - ta))
            if worst is None or abs(b[j] - a[j]) / (tb - ta) > worst[1]:
                worst = (j, abs(b[j] - a[j]) / (tb - ta), tb - ts, b[j] - a[j], tb - ta)
    full = n.snap(n.js, ts - 0.3, ts + 1.5)
    stop_series = {"t": [round(t - ts, 4) for t, _ in full],
                   **{j: [round(v[j], 5) for _, v in full] for j in ("left_hip_pitch_joint", "left_knee_joint", "left_ankle_pitch_joint")}}
    check("stop_legs_hold", len(seq) > 10 and spd < TH["stop_leg_speed_rad_s"],
          {"max_leg_speed": spd, "n": len(seq), "worst(joint, speed, t_after_stop, dq, dt)": worst})
    check("resume", n.set_mode("idle") and n.set_mode("camera"), n.mode)

    # pose loss: everything holds
    hold(make_pose_legs(legs_q(left_hip_pitch=-0.8, left_knee=1.0)))
    before = n.last(n.js)
    tl = time.time()
    snd.on = False
    time.sleep(2.0)
    seq = n.snap(n.js, tl + 0.2)
    dev = max((abs(v[j] - before[j]) for _, v in seq for j in LEG_JOINTS + WAIST_JOINTS), default=None)
    check("pose_loss_holds", dev is not None and dev < TH["pose_loss_hold_max_rad"], {"max_dev": dev, "n": len(seq)})

    res = {"thresholds": TH, "checks": checks, "stop_series": stop_series, "verdict": "PASS" if all(c["pass"] for c in checks.values()) else "FAIL"}
    snd.alive = False
    Path(out_path).write_text(json.dumps(res, indent=1, default=float))
    print(f"{res['verdict']} full_body ({sum(c['pass'] for c in checks.values())}/{len(checks)})", flush=True)
    sys.stdout.flush()
    os._exit(0 if res["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
