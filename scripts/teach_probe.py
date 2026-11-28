#!/usr/bin/env python3
"""Probe for scripts/teach_check.sh: full-body TEACH mode end to end (KINEMATIC), SYNTHETIC HMN1 stream (legs from robot
FK). Text commands on /humanoid/text, replies on /humanoid/reply; replay judged on /joint_states and the base pose.
Thresholds docs/teach_thresholds.yaml (pre-registered).
    python3 scripts/teach_probe.py OUT.json [--mock]
Demo: 1 s still, left knee lift 0.8 s (ends at knee 0), pelvis down 8 cm over 0.3 s, 0.2 m step to the left (lead foot,
weight shift, trail foot: 0.4 s each), 1 s still. 2.27 s of motion; worst joint 0.84 x its speed cap.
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
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, String

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src/humanoid_common"), str(ROOT / "src/humanoid_teleop/test")]
from full_body2_probe import FEET0, Z0, op_pose  # noqa: E402
from synthetic_legs import legs_for  # noqa: E402
from walk_hand_probe import Sender  # noqa: E402

TH = yaml.safe_load((ROOT / "docs/teach_thresholds.yaml").read_text())
LEGS = [f"{s}_{j}_joint" for s in ("left", "right") for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]


class Probe(Node):
    def __init__(self):
        super().__init__("teach_probe")
        self.lock, self.js, self.base, self.replies = threading.Lock(), [], [], []
        self.create_subscription(JointState, "/joint_states", self._js, 200)
        self.create_subscription(PoseStamped, "/humanoid/base/pose", self._base, 100)
        self.create_subscription(String, "/humanoid/reply", lambda m: self.replies.append(json.loads(m.data)), 20)
        self.p_text = self.create_publisher(String, "/humanoid/text", 10)
        self.p_stop = self.create_publisher(Empty, "/humanoid/stop", 10)

    def _js(self, m):
        with self.lock:
            self.js.append((time.time(), dict(zip(m.name, m.position))))

    def _base(self, m):
        with self.lock:
            self.base.append((time.time(), (m.pose.position.x, m.pose.position.y)))

    def snap(self, lst, t0, t1=None):
        with self.lock:
            return [(t, v) for t, v in lst if t >= t0 and (t1 is None or t <= t1)]

    def say(self, text, timeout=None):
        k = len(self.replies)
        self.p_text.publish(String(data=text))
        end = time.time() + (timeout or TH["reply_timeout_s"])
        while time.time() < end and len(self.replies) <= k:
            time.sleep(0.05)
        return self.replies[k] if len(self.replies) > k else {"reply": None, "outcome": "no reply"}


def demo(knee=1.2):
    q0, _ = legs_for((0, 0, Z0), 0.0, FEET0)
    fr = [op_pose(q0)] * 30
    for k in range(1, 25):                                           # knee lift and back to 0, 0.8 s (ends at knee 0)
        s = math.sin(math.pi * k / 24)
        q = dict(q0)
        q.update(left_hip_pitch_joint=-0.9 * s * knee / 1.2, left_knee_joint=knee * s, left_ankle_pitch_joint=-0.3 * s)
        fr.append(op_pose(q))
    f = {s: FEET0[s].copy() for s in FEET0}
    for k in range(1, 10):                                           # pelvis down 8 cm smoothly over 0.3 s (feet planted)
        a = 0.5 - 0.5 * math.cos(math.pi * k / 9)
        fr.append(op_pose(legs_for((0.0, 0.0, Z0 - 0.08 * a), 0.0, f)[0]))
    p = np.array([0.0, 0.0, Z0 - 0.08])
    for side in ("left", "right"):
        start = f[side].copy()
        for k in range(1, 13):                                       # 0.4 s per swing / weight shift
            a = k / 12
            h = min(1.0, max(0.0, (a - 0.25) / 0.5))
            h = h * h * (3 - 2 * h)
            f[side] = start + np.array([0.0, 0.2 * h, 0.06 * math.sin(math.pi * a)])
            fr.append(op_pose(legs_for(p, 0.0, f)[0]))
        if side == "left":
            p0 = p.copy()
            for k in range(1, 13):
                p = p0 + np.array([0.0, 0.2, 0.0]) * k / 12
                fr.append(op_pose(legs_for(p, 0.0, f)[0]))
    return fr + [fr[-1]] * 30


def play(snd, frames):
    for fr in frames:
        t = time.time()
        snd.pose = fr
        time.sleep(max(0.0, 1 / 30 - (time.time() - t)))


def main():
    out = sys.argv[1]
    rclpy.init()
    n = Probe()
    threading.Thread(target=rclpy.spin, args=(n,), daemon=True).start()
    snd = Sender()
    q0, _ = legs_for((0, 0, Z0), 0.0, FEET0)
    snd.pose = op_pose(q0)
    snd.start()
    checks, log = {}, []

    def check(name, ok, value):
        checks[name] = {"pass": bool(ok), "value": value}
        print(f"{'PASS' if ok else 'FAIL'} {name}: {value}", flush=True)

    def say(t, timeout=None):
        r = n.say(t, timeout)
        log.append((t, r))
        print(f"  > {t!r} -> [{r.get('outcome')}] {r.get('reply')}", flush=True)
        return r

    end = time.time() + 90
    while time.time() < end and not n.snap(n.js, time.time() - 1):
        time.sleep(0.5)
    time.sleep(5.0)
    r = say("record a move called kick")
    check("record_starts", r.get("outcome") == "done", r.get("reply"))
    time.sleep(2.0)                                                   # neutral calibration while standing
    play(snd, demo())
    r = say("done")
    import re
    m = re.search(r"\(([0-9.]+) s", r.get("reply") or "")
    dur = float(m.group(1)) if m else None
    lo, hi = TH["saved_duration_range_s"]
    check("saved", r.get("outcome") == "done" and dur is not None and lo <= dur <= hi, r.get("reply"))
    r = say("list moves")
    check("listed", "'kick'" in (r.get("reply") or ""), r.get("reply"))
    t0 = time.time()
    b0 = n.snap(n.base, t0 - 0.5)
    r = say("play kick", timeout=30)
    seq = n.snap(n.js, t0)
    kmax = max((v.get("left_knee_joint", 0.0) for _, v in seq), default=None)
    bs = n.snap(n.base, t0)
    dy = (max(v[1] for _, v in bs) - b0[-1][1][1]) if bs and b0 else None
    check("played", r.get("outcome") == "done" and kmax is not None and kmax > TH["play_min_left_knee_rad"]
          and dy is not None and dy > TH["play_min_base_dy_m"], {"reply": r.get("reply"), "left_knee_max": kmax, "base_dy": dy})
    r = say("rename kick to big kick")
    check("renamed", r.get("outcome") == "done" and "'big kick'" in (say("list moves").get("reply") or ""), r.get("reply"))
    r = say("record a move called deep kick")
    time.sleep(2.0)
    play(snd, demo(knee=2.6))
    r = say("done")
    lst = say("list moves").get("reply") or ""
    check("unsafe_refused", r.get("outcome") == "refused" and "deep kick" not in lst.split("Your moves:")[-1], r.get("reply"))
    # stop during replay: REAL only if the legs are moving when the stop is sent (else FAIL: playback never started)
    k = len(n.replies)
    tp = time.time()
    n.p_text.publish(String(data="play big kick"))
    moving_at = None
    while time.time() - tp < TH["play_start_timeout_s"] and moving_at is None:
        time.sleep(0.02)
        seq = n.snap(n.js, time.time() - 0.15)
        for (ta, a), (tb, b) in zip(seq, seq[1:]):
            if tb > ta and all(j in a and j in b for j in LEGS) and \
                    max(abs(b[j] - a[j]) / (tb - ta) for j in LEGS) > TH["play_moving_min_leg_speed_rad_s"]:
                moving_at = time.time()
                break
    ts = time.time()
    n.p_stop.publish(Empty())
    time.sleep(2.0)
    seq = n.snap(n.js, ts + 0.5, ts + 1.5)
    spd = 0.0
    for (ta, a), (tb, b) in zip(seq, seq[1:]):
        if tb > ta and all(j in a and j in b for j in LEGS):
            spd = max(spd, max(abs(b[j] - a[j]) / (tb - ta) for j in LEGS))
    reply = n.replies[k] if len(n.replies) > k else {}
    check("stop_during_play", moving_at is not None and len(seq) > 10 and spd < TH["stop_play_speed_rad_s"]
          and "played" not in (reply.get("reply") or ""),
          {"moving_when_stopped": moving_at is not None, "text_to_motion_s": None if moving_at is None else moving_at - tp,
           "max_leg_speed_after": spd, "reply": reply.get("reply")})
    r = say("command mode")
    r = say("delete big kick")
    check("deleted", r.get("outcome") == "done", r.get("reply"))
    res = {"thresholds": TH, "checks": checks, "dialog": log, "verdict": "PASS" if all(c["pass"] for c in checks.values()) else "FAIL"}
    snd.alive = False
    Path(out).write_text(json.dumps(res, indent=1, default=str))
    print(f"{res['verdict']} teach ({sum(c['pass'] for c in checks.values())}/{len(checks)})", flush=True)
    sys.stdout.flush()
    os._exit(0 if res["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
