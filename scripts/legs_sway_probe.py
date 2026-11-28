#!/usr/bin/env python3
"""Probe for scripts/legs_sway_check.sh: KINEMATIC leg stepping animation + hip sway -> waist, end to end, SYNTHETIC
HMN1 stream (scripts/walk_hand_probe.Sender). Judged on /joint_states (what Gazebo reports) with URDF FK in the
pelvis frame; thresholds docs/legs_sway_thresholds.yaml (pre-registered).
    python3 scripts/legs_sway_probe.py OUT.json
Phases: calibrate, stand, step left / right / forward / back (+ return to stand each), stop mid-step (legs hold),
resume, sway: turn left, lean forward, left hip up, pose lost (waist holds).
"Lifted" = left ankle more than half of gait.yaml lift_m above its stand height (fixed here, before any run).
"""
from __future__ import annotations

import json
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
from std_msgs.msg import Empty, String

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src/humanoid_common"), str(ROOT / "src/humanoid_teleop/test")]
import synthetic_poses as sp  # noqa: E402
from walk_hand_probe import WALK, Sender  # noqa: E402
from humanoid_common.joints import LEG_JOINTS, WAIST_JOINTS  # noqa: E402
from humanoid_common.kinematics import URDFModel  # noqa: E402
from humanoid_common.paths import G1PL_URDF  # noqa: E402

TH = yaml.safe_load((ROOT / "docs/legs_sway_thresholds.yaml").read_text())
GAIT = yaml.safe_load((ROOT / "src/humanoid_control/config/gait.yaml").read_text())
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
M = URDFModel(G1PL_URDF)
LEGCH = {s: M.chain("pelvis", f"{s}_ankle_roll_link") for s in ("left", "right")}
TORSO = M.chain("pelvis", "torso_link")
SH = {s: M.chain("pelvis", f"{s}_shoulder_pitch_link") for s in ("left", "right")}


def foot(q, side):
    ch = LEGCH[side]
    return ch.fk(np.array([q.get(n, 0.0) for n in ch.joint_names])).joint_origin(f"{side}_ankle_roll_joint")


STAND_Z = foot({}, "left")[2]


def rolled(pose_mp, roll):
    P = np.asarray(pose_mp) @ np.linalg.inv(sp.ROBOT_TO_MP).T
    return (P @ sp.rx(roll).T) @ sp.ROBOT_TO_MP.T


class Probe(Node):
    def __init__(self):
        super().__init__("legs_sway_probe")
        self.lock, self.js, self.mode = threading.Lock(), [], None
        self.create_subscription(JointState, "/joint_states", self._js, 200)
        self.create_subscription(String, "/humanoid/mode", lambda m: setattr(self, "mode", m.data), LATCHED)
        self.p_mode = self.create_publisher(String, "/humanoid/mode_request", 10)
        self.p_stop = self.create_publisher(Empty, "/humanoid/stop", 10)

    def _js(self, m):
        with self.lock:
            self.js.append((time.time(), dict(zip(m.name, m.position))))

    def snap(self, t0, t1=None):
        with self.lock:
            return [(t, q) for t, q in self.js if t >= t0 and (t1 is None or t <= t1)]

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


def legs_ok(seq):
    return [s for s in seq if all(n in s[1] for n in LEG_JOINTS)]


def main():
    out_path = sys.argv[1]
    rclpy.init()
    n = Probe()
    threading.Thread(target=rclpy.spin, args=(n,), daemon=True).start()
    snd = Sender()
    snd.start()
    checks = {}

    def check(name, ok, value):
        checks[name] = {"pass": bool(ok), "value": value}
        print(f"{'PASS' if ok else 'FAIL'} {name}: {value}", flush=True)

    end = time.time() + 90
    while time.time() < end and not legs_ok(n.snap(time.time() - 1)):
        time.sleep(0.5)
    check("legs_in_joint_states", bool(legs_ok(n.snap(time.time() - 1))), "12 leg joints reported")
    check("mode_camera", n.set_mode("camera"), n.mode)
    time.sleep(2.5)

    t0 = time.time()
    time.sleep(TH["stand_s"])
    seq = legs_ok(n.snap(t0))
    worst = max((abs(q[j]) for _, q in seq for j in LEG_JOINTS), default=None)
    check("stand", worst is not None and worst < TH["stand_max_leg_rad"], {"max_leg_rad": worst})

    def step(name, axis, sign, hip, **kw):
        for k, v in kw.items():
            setattr(snd, k, v)
        t0 = time.time()
        time.sleep(TH["step_s"])
        seq = legs_ok(n.snap(t0 + 1.0))                     # skip the spin-up
        snd.dx, snd.scale = 0.0, 1.0
        t = np.array([s[0] for s in seq])
        P = np.array([foot(q, "left") for _, q in seq])
        rng = float(np.ptp([q[f"left_{hip}_joint"] for _, q in seq])) if seq else 0.0
        up = P[:, 2] > STAND_Z + GAIT["lift_m"] / 2 if len(P) else np.array([], bool)
        lifts = int(np.sum(up[1:] & ~up[:-1])) if len(up) else 0
        vel = np.gradient(P[:, axis], t) if len(P) > 2 else np.array([0.0])
        sv = float(vel[up].mean()) if up.any() else 0.0
        ok = rng >= TH["step_min_hip_range_rad"] and lifts >= TH["step_min_lifts"] and sign * sv >= TH["swing_dir_min_m_s"]
        check(name, ok, {"hip_range_rad": rng, "lifts": lifts, "swing_foot_vel_m_s": sv, "n": len(seq)})
        t1 = time.time()
        time.sleep(TH["return_to_stand_s"])
        last = legs_ok(n.snap(time.time() - 0.3))
        w = max((abs(q[j]) for _, q in last for j in LEG_JOINTS), default=None)
        check(name + "_back_to_stand", w is not None and w < TH["stand_max_leg_rad"], {"max_leg_rad": w,
                                                                                   "after_s": time.time() - t1})

    fs_l, fs_f = 2 * WALK["full_scale_lat"], 2 * WALK["full_scale_fwd"]
    step("step_left", 1, +1, "hip_roll", dx=fs_l)
    step("step_right", 1, -1, "hip_roll", dx=-fs_l)
    step("step_forward", 0, +1, "hip_pitch", scale=1 + fs_f)
    step("step_back", 0, -1, "hip_pitch", scale=1 - fs_f)

    # stop mid-step: legs hold
    snd.scale = 1 + fs_f
    time.sleep(2.0)
    ts = time.time()
    n.p_stop.publish(Empty())
    time.sleep(TH["stop_settle_s"] + 1.2)
    seq = legs_ok(n.snap(ts + TH["stop_settle_s"], ts + TH["stop_settle_s"] + 1.0))
    spd = 0.0
    for (ta, a), (tb, b) in zip(seq, seq[1:]):
        if tb > ta:
            spd = max(spd, max(abs(b[j] - a[j]) / (tb - ta) for j in LEG_JOINTS))
    check("stop_legs_hold", len(seq) > 10 and spd < TH["stop_leg_speed_rad_s"], {"max_leg_speed_rad_s": spd, "n": len(seq)})
    snd.scale = 1.0
    check("resume_mode", n.set_mode("idle") and n.set_mode("camera"), n.mode)
    time.sleep(2.5)

    def waist_now():
        s = n.snap(time.time() - 0.3)
        return dict(s[-1][1]) if s else {}

    def sway(name, pose, test):
        snd.pose = pose
        time.sleep(TH["sway_s"])
        q = waist_now()
        ok, val = test(q)
        check(name, ok, {**val, "waist": {j: q.get(j) for j in WAIST_JOINTS}})
        snd.pose = sp.make_pose()
        time.sleep(2.0)

    def torso(q):
        return TORSO.fk(np.array([q.get(j, 0.0) for j in TORSO.joint_names])).tip

    sway("sway_turn_left", sp.make_pose(pelvis_yaw=0.4),
         lambda q: (torso(q)[1, 0] > TH["sway_turn_min"], {"torso_x_y": float(torso(q)[1, 0])}))
    sway("sway_lean_forward", sp.make_pose(torso_ypr=(0, 0, 0.3)),
         lambda q: (torso(q)[0, 2] > TH["sway_lean_min"], {"torso_z_x": float(torso(q)[0, 2])}))

    def roll_test(q):
        z = {s: SH[s].fk(np.array([q.get(j, 0.0) for j in SH[s].joint_names])).joint_origin(f"{s}_shoulder_pitch_joint")[2]
             for s in SH}
        return z["left"] - z["right"] > TH["sway_roll_min_m"], {"left_minus_right_m": float(z["left"] - z["right"])}

    sway("sway_left_hip_up", rolled(sp.make_pose(), 0.2), roll_test)

    # pose lost while swayed: waist holds
    snd.pose = sp.make_pose(pelvis_yaw=0.4)
    time.sleep(TH["sway_s"])
    before = waist_now()
    tl = time.time()
    snd.on = False
    time.sleep(2.0)
    seq = n.snap(tl + 0.2)
    dev = max((abs(q[j] - before[j]) for _, q in seq for j in WAIST_JOINTS if j in q and j in before), default=None)
    check("sway_hold_on_pose_loss", dev is not None and dev < TH["sway_hold_max_rad"], {"max_dev_rad": dev, "n": len(seq)})

    res = {"thresholds": TH, "gait": GAIT, "checks": checks,
           "verdict": "PASS" if all(c["pass"] for c in checks.values()) else "FAIL"}
    snd.alive = False
    Path(out_path).write_text(json.dumps(res, indent=1, default=float))
    print(f"{res['verdict']} legs_sway ({sum(c['pass'] for c in checks.values())}/{len(checks)})", flush=True)
    sys.stdout.flush()
    os._exit(0 if res["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
