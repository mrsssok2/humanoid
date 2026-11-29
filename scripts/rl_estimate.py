#!/usr/bin/env python3
"""MEASURED training throughput from a run's progress.jsonl -> GPU hours (and cost) for a target step count.
Run it after the 15-min Colab smoke run, BEFORE any paid run.

    python scripts/rl_estimate.py CKPT_DIR [--target 200e6] [--usd-per-h 0.5] [--budget-usd 10]

Throughput = env steps / wall seconds between evaluations, EXCLUDING the first interval (JIT compilation) - so the
estimate needs >= 3 progress rows in one session (the smoke run makes 4). Overheads not in the rate: install
(~5-10 min), compile (the first interval, reported), checkpoint writes are inside the intervals.
"""
import argparse
import json
import sys
from pathlib import Path


def throughput(rows):
    """rows: progress dicts of ONE session in order ({"step", "wall_s"}). -> (steps/s, compile_s)"""
    if len(rows) < 3:
        raise ValueError(f"need >= 3 progress rows (got {len(rows)}): first interval is JIT compile")
    compile_s = rows[1]["wall_s"] - rows[0]["wall_s"]
    steps = rows[-1]["step"] - rows[1]["step"]
    secs = rows[-1]["wall_s"] - rows[1]["wall_s"]
    if steps <= 0 or secs <= 0:
        raise ValueError("no progress after the first interval")
    return steps / secs, compile_s


def estimate(rate, compile_s, target, usd_per_h=None, budget=None, overhead_s=600.0):
    h = (target / rate + compile_s + overhead_s) / 3600.0
    out = {"steps_per_s": rate, "compile_s": compile_s, "target_steps": target, "gpu_hours": h}
    if usd_per_h is not None:
        out["usd"] = h * usd_per_h
        if budget is not None:
            out["fits_budget"] = out["usd"] <= budget
            out["runs_in_budget"] = int(budget // out["usd"]) if out["usd"] > 0 else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt_dir")
    ap.add_argument("--target", type=float, default=200e6, help="env steps of the full run (Playground G1: 200M)")
    ap.add_argument("--usd-per-h", type=float, default=None, help="current price of the GPU you would rent")
    ap.add_argument("--budget-usd", type=float, default=10.0)
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(Path(a.ckpt_dir) / "progress.jsonl")]
    # one session = rows until wall_s goes back down (a restart begins at 0)
    sessions, cur = [], []
    for r in rows:
        if cur and r["wall_s"] < cur[-1]["wall_s"]:
            sessions.append(cur)
            cur = []
        cur.append(r)
    sessions.append(cur)
    best = max(sessions, key=len)
    rate, comp = throughput(best)
    gpu = (Path(a.ckpt_dir) / "gpu.txt").read_text().strip() if (Path(a.ckpt_dir) / "gpu.txt").exists() else "?"
    res = {"gpu": gpu, **estimate(rate, comp, a.target, a.usd_per_h, a.budget_usd)}
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
