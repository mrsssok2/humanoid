#!/usr/bin/env python3
"""Rank stage-2 candidates by the plan section 25 rule and write SELECTION.json.
    python scripts/select_stage2_ckpt.py BATCH_DIR
BATCH_DIR/step0/result.json is the reference; every other BATCH_DIR/<name>/result.json is a candidate, its training
steps read from BATCH_DIR/<name>/STEPS."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/humanoid_rl"))
from humanoid_rl.stage2.select import TOL, completion, key, n_close, rank  # noqa: E402


def main():
    d = Path(sys.argv[1])
    step0 = json.loads((d / "step0/result.json").read_text())
    cands = {}
    for r in sorted(d.glob("*/result.json")):
        if r.parent.name != "step0":
            cands[r.parent.name] = (int((r.parent / "STEPS").read_text()), json.loads(r.read_text()))
    order = rank(cands, step0)
    ref = completion(step0)
    print("step0 completion:", {c: round(v, 2) for c, v in ref.items()})
    rows = []
    for n in order:
        steps, r = cands[n]
        ch = r["checks"]
        row = {"name": n, "steps": steps, "n_close": n_close(r, step0), "of": len(ref),
               "stand": ch["stand_20s"]["value"], "joint_rms": ch["joint_rms"]["value"],
               "keypoint": ch["keypoint_mpjpe"]["value"], "completion": completion(r),
               "root_drift (not ranked)": ch["root_drift_per_10s"]["value"],
               "speed_caps (not ranked)": ch["speed_caps"]["value"], "verdict (not ranked)": r["verdict"],
               "key": key(r, step0, steps)}
        rows.append(row)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k != "key"}))
    (d / "SELECTION.json").write_text(json.dumps({"rule": "plan section 25", "tol": TOL, "selected": order[0],
                                                  "ranking": rows}, indent=1))
    print("SELECTED (DEV only; held-out waits for the user's review):", order[0])


if __name__ == "__main__":
    main()
