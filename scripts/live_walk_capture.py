#!/usr/bin/env python3
"""Live logger for the hand grip + KINEMATIC walking session (run inside the session container):
    python3 scripts/live_walk_capture.py LABEL SECONDS OUT.json
LABEL (rule fixed here, before the session):
  left / right      operator steps to THEIR left / right and holds: base dy > +0.10 m / < -0.10 m, |dx| < 0.10 m
  forward / back    operator steps toward / away from the camera:  base dx > +0.10 m / < -0.10 m, |dy| < 0.10 m
  still             operator stands at neutral: |d| < 0.03 m
  fist_left / fist_right   that hand closes, the other stays open: max grip of that side > 0.8, other side's max < 0.3
  knee_left / knee_right   (full body) that robot knee max > 0.6 rad, the other knee max < 0.3 rad
  squat             (full body) both robot knees max > 0.6 rad and the base (pelvis) height drops > 0.05 m
  free / sway       no verdict (INFO)
Also (INFO, legs + sway session): left-foot lifts in the window (URDF FK from /joint_states, > half gait lift_m),
waist yaw / roll / pitch ranges.
Also records: HumanPose fps, anchor / hands present fractions, walk states, intent and base cmd ranges, grip ranges.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from collections import Counter

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from humanoid_interfaces.msg import HumanPose


class Rec(Node):
    def __init__(self):
        super().__init__("live_walk_capture")
        self.lock = threading.Lock()
        self.d = {k: [] for k in ("pose", "intent", "cmd", "base", "grip", "state", "js")}
        add = lambda k, v: (self.lock.acquire(), self.d[k].append((time.time(), v)), self.lock.release())  # noqa: E731
        self.create_subscription(HumanPose, "/humanoid/human_pose",
                                 lambda m: add("pose", (m.valid, m.has_pose, m.has_anchor, m.has_left_hand, m.has_right_hand,
                                                        list(m.anchor))), 50)
        self.create_subscription(TwistStamped, "/humanoid/walk/intent",
                                 lambda m: add("intent", (m.twist.linear.x, m.twist.linear.y, m.twist.angular.z)), 100)
        self.create_subscription(TwistStamped, "/humanoid/base/cmd_vel",
                                 lambda m: add("cmd", (m.twist.linear.x, m.twist.linear.y, m.twist.angular.z)), 100)
        self.create_subscription(PoseStamped, "/humanoid/base/pose",
                                 lambda m: add("base", (m.pose.position.x, m.pose.position.y, m.pose.position.z)), 100)
        self.create_subscription(JointState, "/humanoid/teleop/hand_grip", lambda m: add("grip", dict(zip(m.name, m.position))), 100)
        self.create_subscription(String, "/humanoid/walk/state", lambda m: add("state", m.data), 100)
        self.create_subscription(JointState, "/joint_states", lambda m: add("js", dict(zip(m.name, m.position))), 200)


def rng(a):
    a = np.asarray(a, float)
    return {"min": a.min(axis=0).round(3).tolist(), "max": a.max(axis=0).round(3).tolist()} if len(a) else None


def main():
    label, secs, path = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    rclpy.init()
    r = Rec()
    threading.Thread(target=rclpy.spin, args=(r,), daemon=True).start()
    time.sleep(secs)
    with r.lock:
        d = {k: list(v) for k, v in r.d.items()}
    out = {"label": label, "seconds": secs}
    p = [v for _, v in d["pose"]]
    out["input"] = {"fps": len(p) / secs, "valid_pose": float(np.mean([a and b for a, b, *_ in p])) if p else 0.0,
                    "anchor": float(np.mean([x[2] for x in p])) if p else 0.0,
                    "left_hand": float(np.mean([x[3] for x in p])) if p else 0.0,
                    "right_hand": float(np.mean([x[4] for x in p])) if p else 0.0}
    out["walk_states"] = dict(Counter(v for _, v in d["state"]))
    out["intent"], out["cmd"] = rng([v for _, v in d["intent"]]), rng([v for _, v in d["cmd"]])
    b = [v for _, v in d["base"]]
    dx, dy = (np.array(b[-1][:2]) - np.array(b[0][:2])).tolist() if len(b) > 1 else (float("nan"), float("nan"))
    zdrop = float(b[0][2] - min(x[2] for x in b)) if b else float("nan")
    out["base_z_drop"] = zdrop
    out["base_d_xy"] = [dx, dy]
    gl = [v["left_hand_grip"] for _, v in d["grip"] if "left_hand_grip" in v]
    gr = [v["right_hand_grip"] for _, v in d["grip"] if "right_hand_grip" in v]
    out["grip"] = {"left": [min(gl), max(gl)] if gl else None, "right": [min(gr), max(gr)] if gr else None}
    L, R = (max(gl) if gl else np.nan), (max(gr) if gr else np.nan)
    rules = {"left": dy > 0.10 and abs(dx) < 0.10, "right": dy < -0.10 and abs(dx) < 0.10,
             "forward": dx > 0.10 and abs(dy) < 0.10, "back": dx < -0.10 and abs(dy) < 0.10,
             "still": np.hypot(dx, dy) < 0.03, "fist_left": L > 0.8 and R < 0.3, "fist_right": R > 0.8 and L < 0.3}
    js = [q for _, q in d["js"]]
    waist = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
    out["waist_range"] = {n: [min(q.get(n, 0) for q in js), max(q.get(n, 0) for q in js)] for n in waist} if js else None
    if js and "left_knee_joint" in js[0]:
        from humanoid_common.kinematics import URDFModel
        from humanoid_common.paths import G1PL_URDF
        ch = URDFModel(G1PL_URDF).chain("pelvis", "left_ankle_roll_link")
        z = np.array([ch.fk(np.array([q[n] for n in ch.joint_names])).joint_origin("left_ankle_roll_joint")[2] for q in js[::4]])
        z0 = ch.fk(np.zeros(len(ch.joint_names))).joint_origin("left_ankle_roll_joint")[2]
        up = z > z0 + 0.0075
        out["left_foot_lifts"] = int(np.sum(up[1:] & ~up[:-1]))
    kl = max((q.get("left_knee_joint", 0.0) for q in js), default=0.0)
    kr = max((q.get("right_knee_joint", 0.0) for q in js), default=0.0)
    out["knee_max"] = {"left": kl, "right": kr}
    rules.update({"knee_left": kl > 0.6 and kr < 0.3, "knee_right": kr > 0.6 and kl < 0.3,
                  "squat": kl > 0.6 and kr > 0.6 and zdrop > 0.05})
    out["verdict"] = ("PASS" if rules[label] else "FAIL") if label in rules else "INFO"
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(f"{out['verdict']} {label}: base d ({dx:+.2f}, {dy:+.2f}) m, grip L {out['grip']['left']} R {out['grip']['right']}")
    print(f"  input {out['input']}, states {out['walk_states']}, cmd {out['cmd']}")
    print(f"  legs: knee max {out['knee_max']}, base z drop {zdrop:+.3f} m, left-foot lifts {out.get('left_foot_lifts')}; "
          f"waist range {out.get('waist_range')}")
    sys.stdout.flush()
    import os
    os._exit(0)


if __name__ == "__main__":
    main()
