#!/usr/bin/env python3
"""Health check of a stage-1 run folder (smoke or full): checkpoints, progress, NaNs, reward trend, export. No jax.

    python scripts/rl_check_run.py CKPT_DIR [--expect-steps 200e6]

Checks (each PASS / FAIL / INFO):
  sessions      : session dirs s000, s001, ... and their newest checkpoint (one session per (re)start)
  steps         : env steps done (summed over sessions) vs --expect-steps (default: from the run's own log)
  done          : DONE marker present (training finished)
  finite        : every eval reward in progress.jsonl is finite (no NaN / inf)
  reward_trend  : eval/episode_reward of the last eval vs the first (INFO for the smoke run, FAIL if it fell in a full run)
  export        : export/policy.json present, finite weights, 12 outputs (legs-only)
This says whether the RUN is healthy. Whether the POLICY is good is decided only by scripts/rl_eval_stage1.py against
the pre-registered thresholds.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt_dir")
    ap.add_argument("--expect-steps", type=float, default=None)
    a = ap.parse_args()
    d = Path(a.ckpt_dir)
    out, ok = [], True

    def rep(name, status, msg):
        nonlocal ok
        ok &= status != "FAIL"
        out.append(f"{status:4s} {name}: {msg}")

    sess = []
    for s in sorted(d.glob("s[0-9][0-9][0-9]")):
        steps = sorted(int(p.name) for p in s.iterdir() if p.is_dir() and re.fullmatch(r"\d+", p.name))
        sess.append((s.name, steps[-1] if steps else None, len(steps)))
    rep("sessions", "PASS" if any(x[1] for x in sess) else "FAIL",
        ", ".join(f"{n}: {k} checkpoints, newest {st}" for n, st, k in sess) or "no session dir / checkpoint")
    done = sum(st or 0 for _, st, _ in sess)
    meta = None
    log = d / "train.log"
    if log.exists():
        for line in log.read_text(errors="replace").splitlines():
            k = line.find('{"env"')            # simulator warnings may be printed on the same line, without a newline
            if k >= 0:
                try:
                    meta = json.loads(line[k:])
                except json.JSONDecodeError:
                    pass
    target = a.expect_steps or (meta or {}).get("total")
    rep("steps", "INFO", f"{done:,} env steps done" + (f" of {int(target):,} ({100 * done / target:.0f} %)" if target else ""))
    rep("done", "PASS" if (d / "DONE").exists() else "INFO", "DONE present" if (d / "DONE").exists() else
        "not finished (re-run the training cell to resume)")
    rows = [json.loads(x) for x in (d / "progress.jsonl").read_text().splitlines() if x.strip()] \
        if (d / "progress.jsonl").exists() else []
    vals = [r.get("eval/episode_reward") for r in rows]
    bad = [r["step"] for r, v in zip(rows, vals) if v is None or not math.isfinite(v)]
    rep("finite", "FAIL" if bad or not rows else "PASS",
        f"{len(rows)} evals, non-finite at steps {bad}" if bad else f"{len(rows)} evals, all rewards finite")
    if len(vals) >= 2 and not bad:
        first, last, best = vals[0], vals[-1], max(vals)
        smoke = bool((meta or {}).get("smoke"))
        status = "INFO" if smoke or last >= first else "FAIL"
        rep("reward_trend", status, f"first {first:.2f} -> last {last:.2f} (best {best:.2f})"
            + (" [smoke run: 5M steps is too short to judge learning]" if smoke else ""))
    pj = d / "export" / "policy.json"
    if pj.exists():
        p = json.loads(pj.read_text())
        flat = [v for w in p["weights"] for row in w for v in row] + [v for b in p["biases"] for v in b]
        finite = all(math.isfinite(v) for v in flat + p["obs_mean"] + p["obs_std"])
        n_out = len(p["biases"][-1])
        rep("export", "PASS" if finite and n_out == 12 else "FAIL",
            f"policy.json: {len(p['weights'][0])} inputs -> {n_out} outputs, weights finite: {finite}")
    else:
        rep("export", "INFO" if not (d / "DONE").exists() else "FAIL", "no export/policy.json yet")
    print("\n".join(out))
    print(f"run check ({'OK' if ok else 'PROBLEM'})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
