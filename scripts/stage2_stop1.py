#!/usr/bin/env python3
"""STOP-1 verdict for a stage-2 cloud round (plan section 30; tests test_stage2_round3.py), printed before the y/N.
Compares the smoke's partial DEV with step 0 on the SAME segments (step 0 = mean over its seeds of those segments):
  completion drop > 0.15 in any category; smoke last eval episode length < 0.5 x first;
  futility: smoke raw over-speed frame fraction > 0.95 x step 0's.     python scripts/stage2_stop1.py RUN_DIR"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

DROP_MAX, LEN_MIN_RATIO, FUTILITY = 0.15, 0.5, 0.95


def stop1(step0_eps, smoke_eps, cats_of, ep_len_first, ep_len_last):
    segs = {e["segment"] for e in smoke_eps}
    base = [e for e in step0_eps if e["segment"] in segs]
    why = []

    def by_cat(eps):
        per = defaultdict(lambda: defaultdict(list))          # cat -> segment -> [completed...]
        for e in eps:
            for c in cats_of(e["segment"]):
                per[c][e["segment"]].append(float(e["completed"]))
        return {c: sum(sum(v) / len(v) for v in d.values()) / len(d) for c, d in per.items()}

    b, s = by_cat(base), by_cat(smoke_eps)
    for c in sorted(s):
        if c in b and b[c] - s[c] > DROP_MAX:
            why.append(f"completion {c}: {b[c]:.3f} -> {s[c]:.3f} (drop {b[c] - s[c]:.3f} > {DROP_MAX})")
    if ep_len_first and ep_len_last < LEN_MIN_RATIO * ep_len_first:
        why.append(f"episode length {ep_len_first:.0f} -> {ep_len_last:.0f} (< {LEN_MIN_RATIO} x)")

    def raw_frac(eps):
        return sum(e["raw_over_speed_frames"] for e in eps) / max(1, sum(e["frames"] for e in eps))

    rb, rs = raw_frac(base), raw_frac(smoke_eps)
    if rs > FUTILITY * rb:
        why.append(f"raw over-speed {rb:.3f} -> {rs:.3f} (> {FUTILITY} x step 0: futility)")
    return bool(why), why


def main():
    run = Path(sys.argv[1])
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "src/humanoid_rl")]
    from humanoid_rl.stage2.reference import categories_of_dev, load_dev_set
    dev = load_dev_set()
    s0 = json.loads((run / "step0/eval_dev/result.json").read_text())["episodes"]
    sm = json.loads((run / "smoke/eval_dev_partial/result.json").read_text())["episodes"]
    rows = [json.loads(x) for x in (run / "smoke/progress.jsonl").read_text().splitlines() if x.strip()]
    lens = [r["eval/avg_episode_length"] for r in rows if "eval/avg_episode_length" in r]
    stop, why = stop1(s0, sm, lambda seg: categories_of_dev(dev, seg.split("#")[0]),
                      lens[0] if lens else 0, lens[-1] if lens else 0)
    print(">>> STOP-1 (plan 30):", "ANSWER N" if stop else "no stop condition met (y is allowed)")
    for w in why:
        print("    -", w)
    return 1 if stop else 0


if __name__ == "__main__":
    sys.exit(main())
