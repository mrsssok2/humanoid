#!/usr/bin/env python3
"""Operator waist angles vs robot waist joints from a live_record.py JSONL file (host, numpy only):
    python3 scripts/waist_compare.py docs/results/data/liveN/record.jsonl
Per axis (yaw, roll, pitch; operator relative to its median over the first 2 s of valid frames, as the neutral):
operator range (p5..p95), robot range, gain (least-squares slope robot vs operator at the best lag 0..0.5 s),
rms error after gain 1, the lag, and the fraction of frames where the robot sat at its safety limit.
"""
import json
import sys

import numpy as np

LIM = {"yaw": (-0.8, 0.8), "roll": (-0.35, 0.35), "pitch": (-0.3, 0.5)}     # safety.yaml waist overrides


def main():
    rows = [json.loads(l) for l in open(sys.argv[1])]
    rows = [r for r in rows if "op_waist" in r and r.get("robot_waist") and None not in r["robot_waist"]]
    if len(rows) < 30:
        sys.exit(f"only {len(rows)} usable frames")
    t = np.array([r["t"] for r in rows])
    op = np.array([r["op_waist"] for r in rows])
    rb = np.array([r["robot_waist"] for r in rows])
    op = op - np.median(op[t < t[0] + 2.0], axis=0)
    dt = float(np.median(np.diff(t)))
    print(f"{len(rows)} frames over {t[-1] - t[0]:.0f} s ({1 / dt:.1f} fps)")
    for k, ax in enumerate(("yaw", "roll", "pitch")):
        best = None
        for lag in range(0, int(0.5 / dt) + 1):
            a, b = op[: len(op) - lag, k], rb[lag:, k]
            e = float(np.sqrt(np.mean((b - a) ** 2)))
            if best is None or e < best[0]:
                g = float(np.dot(a, b) / max(np.dot(a, a), 1e-12))
                best = (e, lag * dt, g)
        lo, hi = LIM[ax]
        at_lim = float(np.mean((rb[:, k] <= lo + 1e-3) | (rb[:, k] >= hi - 1e-3)))
        print(f"{ax:5s} operator p5..p95 {np.percentile(op[:, k], 5):+.2f}..{np.percentile(op[:, k], 95):+.2f} rad, "
              f"robot {np.percentile(rb[:, k], 5):+.2f}..{np.percentile(rb[:, k], 95):+.2f}; gain {best[2]:.2f}, "
              f"rms err {np.degrees(best[0]):.1f} deg at lag {best[1]:.2f} s, at limit {at_lim:.0%}")


if __name__ == "__main__":
    main()
