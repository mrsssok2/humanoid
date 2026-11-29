#!/usr/bin/env python3
"""MEASURED training throughput from a run's progress.jsonl -> GPU hours (and cost) for a target step count.
Run it after the 15-min Colab smoke run, BEFORE any paid run.

    python scripts/rl_estimate.py CKPT_DIR [--target 200e6] [--inr-per-h PRICE] [--cap-inr 1000] [--spent-inr S]
                                  [--hours 3 5]      # size ONE run to a wall-clock window instead of a step target

Budget rule (user, 2026-11-29): cloud hard cap Rs 1000 (~$11), prefer Rs 0 (Colab free). A paid run (RunPod RTX 3090
Community) only if Colab is too slow, only after this estimate fits the cap, and only after the user's explicit OK.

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


def estimate(rate, compile_s, target, inr_per_h=None, cap_inr=1000.0, overhead_s=600.0):
    h = (target / rate + compile_s + overhead_s) / 3600.0
    out = {"steps_per_s": rate, "compile_s": compile_s, "target_steps": target, "gpu_hours": h}
    if inr_per_h is not None:
        out["inr_per_h"] = inr_per_h
        out["inr"] = h * inr_per_h
        out["cap_inr"] = cap_inr
        out["fits_cap"] = out["inr"] <= cap_inr
        out["runs_in_cap"] = int(cap_inr // out["inr"]) if out["inr"] > 0 else None
    return out


def size_for_hours(rate, compile_s, hours, inr_per_h=None, overhead_s=600.0):
    """Env steps that fit in `hours` of rented time (compile + install/setup overhead taken out) and its cost."""
    steps = max(0.0, (hours * 3600.0 - compile_s - overhead_s) * rate)
    out = {"hours": hours, "steps": steps}
    if inr_per_h is not None:
        out["inr"] = hours * inr_per_h
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt_dir")
    ap.add_argument("--target", type=float, default=200e6, help="env steps of the full run (Playground G1: 200M)")
    ap.add_argument("--inr-per-h", type=float, default=None, help="CURRENT price (Rs/h) of the GPU you would rent")
    ap.add_argument("--cap-inr", type=float, default=1000.0, help="hard cloud cap (user rule: Rs 1000, shared)")
    ap.add_argument("--spent-inr", type=float, default=0.0, help="already spent from the shared cap (incl. speed tests)")
    ap.add_argument("--hours", type=float, nargs="*", default=None, help="size one run to these wall-clock hours")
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
    left = a.cap_inr - a.spent_inr
    res = {"gpu": gpu, "spent_inr": a.spent_inr, "cap_left_inr": left,
           **estimate(rate, comp, a.target, a.inr_per_h, left)}
    if a.hours:
        res["sized_runs"] = [{**size_for_hours(rate, comp, h, a.inr_per_h),
                              "fits_cap_left": (h * a.inr_per_h <= left) if a.inr_per_h is not None else None}
                             for h in a.hours]
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
