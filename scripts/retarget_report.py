#!/usr/bin/env python3
"""Measure retargeting accuracy on synthetic poses (host CPU, no ROS). Prints a markdown table.

Usage: .venv/bin/python scripts/retarget_report.py [--n 300] [--noise 0.01]
Numbers are for *synthetic* poses built from random reachable robot configurations; real
MediaPipe output is noisier and biased (depth especially) and has not been measured yet.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/humanoid_common"), str(ROOT / "src/humanoid_teleop"), str(ROOT / "src/humanoid_teleop/test")]
import synthetic_poses as sp  # noqa: E402
from humanoid_teleop.retarget import RetargetConfig, Retargeter, URDFModel  # noqa: E402

URDF = ROOT / "src/humanoid_description/urdf/upstream/g1_pl.urdf"


def ang(a, b):
    return np.degrees(np.arccos(np.clip(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


def arm_vectors(model, side, joints):
    ch = model.chain("torso_link", f"{side}_wrist_yaw_link")
    fr = ch.fk([joints[n] for n in ch.joint_names])
    s, e, w = (fr.joint_origin(f"{side}_{k}_joint") for k in ("shoulder_roll", "elbow", "wrist_roll"))
    R = fr.tip[:3, :3]
    return dict(upper=e - s, fore=w - e, hand=R[:, 0], palm=R @ ([0, -1, 0] if side == "left" else [0, 1, 0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--noise", type=float, default=0.01, help="landmark noise std, metres")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    model = URDFModel(URDF)
    ch = model.chain("torso_link", "left_wrist_yaw_link")
    lo, hi = ch.lower, ch.upper
    rows = []
    for noise in (0.0, a.noise):
        rt = Retargeter(RetargetConfig(URDF, smoothing=False))
        errs = {k: [] for k in ("upper", "fore", "hand", "palm")}
        ms = []
        for _ in range(a.n):
            q = lo + (hi - lo) * (0.05 + 0.9 * rng.random(7))
            v = arm_vectors(model, "left", dict(zip(ch.joint_names, q)))
            lm = sp.make_pose(left=v) + rng.normal(scale=noise, size=(33, 3)) if noise else sp.make_pose(left=v)
            rt.reset()
            t0 = time.perf_counter()
            res = rt.retarget(lm, t=0.0)
            ms.append((time.perf_counter() - t0) * 1e3)
            w = arm_vectors(model, "left", res.joints)
            for k in errs:
                errs[k].append(ang(w[k], v[k]))
        rows.append((noise, {k: (np.median(e), np.percentile(e, 95)) for k, e in errs.items()}, np.median(ms)))
    print(f"Left arm, {a.n} random reachable configurations (cold start, no smoothing)\n")
    print("| landmark noise | upper arm med/p95 | forearm med/p95 | hand dir med/p95 | palm med/p95 | cold-start ms (median) |")
    print("|---|---|---|---|---|---|")
    for noise, r, m in rows:
        cells = " | ".join(f"{r[k][0]:.1f}° / {r[k][1]:.1f}°" for k in ("upper", "fore", "hand", "palm"))
        print(f"| {noise * 100:.1f} cm | {cells} | {m:.1f} |")


if __name__ == "__main__":
    main()
