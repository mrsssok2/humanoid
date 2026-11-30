#!/usr/bin/env python3
"""Held-out evaluation of a STAGE-1 legs-only policy in the env it was trained on (Playground G1, JAX), against
docs/rl_phase2_thresholds.yaml (`fall`, `velocity_tracking`, `upper_body_disturbance`). CPU or GPU; no training.

    python scripts/rl_eval_stage1.py OUT_DIR --policy CKPT/export/policy.json [--episodes N] [--episode-s S]
                                     [--profiles a,b] [--commands a,b]

Every (velocity command x upper-body profile x seed) is one episode; all run batched (vmap + lax.scan). The upper
body follows the held-out profile sequences (eval seeds >= 1000; disturbance.Generator) - external, not the training
process. Pushes and domain randomisation are OFF here (nominal); randomised falls + the stop test are reported NOT RUN.
STAND START (INC-0056, user decision 2026-11-30, applied to DEV and held-out alike, thresholds unchanged): stand-drift
episodes (zero command) start FROM REST - zero initial base velocity (G1LegsJoystick.reset_from_rest). Before, they
inherited Playground's reset velocity U(-0.5, 0.5) m/s, rad/s per axis, so the drift included push recovery, which
belongs to the randomised / push checks. `--stand-start random` reproduces the old definition (re-scoring only).
Every case keeps its key from the FULL case list (key_index), so --profiles / --commands filters replay the same episodes.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_rl", "humanoid_common", "humanoid_safety", "humanoid_teleop")]
from humanoid_rl import eval_stage1_core as core            # noqa: E402  (shared with the in-training quick DEV probe)
from humanoid_rl.train.variants import VARIANTS              # noqa: E402

DEV = "--dev" in sys.argv                          # DEV set (tunable) instead of the held-out set
TH, EV = core.load_sets(DEV)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--policy", required=True)
    ap.add_argument("--episodes", type=int, default=TH["upper_body_disturbance"]["episodes_per_profile"])
    ap.add_argument("--episode-s", type=float, default=TH["sim"]["episode_s"])
    ap.add_argument("--profiles", default=",".join(k for k, v in EV["upper_body"].items() if v["kind"] != "clips"))
    ap.add_argument("--commands", default=",".join(EV["velocity"]))
    ap.add_argument("--dev", action="store_true", help="DEV set (src/humanoid_rl/eval/dev_stage1.yaml), not held-out")
    ap.add_argument("--variant", default="v1", choices=VARIANTS, help="the env variant the policy was trained on")
    ap.add_argument("--stand-start", default="rest", choices=["rest", "random"],
                    help="stand-drift episodes: rest (INC-0056 definition) or random (old: Playground reset velocity)")
    a = ap.parse_args()

    import jax

    env = core.eval_env(a.variant)
    b = core.build_cases(env, EV, a.dev, a.episodes, a.episode_s, a.profiles.split(","), a.commands.split(","),
                         a.stand_start)
    episode = core.make_episode(env, core.mlp_act(json.load(open(a.policy))))
    out = jax.jit(jax.vmap(episode))(b["keys"], b["ub"], b["cmd"], b["from_rest"])
    res, checks = core.score(out, b, TH)
    th = TH["upper_body_disturbance"]
    full = a.episodes >= th["episodes_per_profile"] and a.episode_s >= TH["sim"]["episode_s"]
    not_run = ["randomised falls (DR + pushes)", "stop test", "cmu_upper_body profile (needs local CMU clips)"]
    ok = all(v[0] for v in checks.values())
    verdict = "FAIL" if not ok else ("PASS (nominal part)" if full else "PARTIAL-PASS (reduced episodes / length)")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump({"policy": a.policy, "stand_start": a.stand_start, "checks": {k: {"pass": v[0], "value": v[1]} for k, v in checks.items()},
               "not_run": not_run, "verdict": verdict, "episodes": res}, open(Path(a.out) / "result.json", "w"),
              indent=1, default=float)
    for k, v in checks.items():
        print(f"{'PASS' if v[0] else 'FAIL'} {k}: {v[1]}")
    print("NOT RUN:", "; ".join(not_run))
    if a.dev:
        verdict = "DEV " + verdict + " (DEV set: tuning only, never a result)"
    json.dump(core.breakdown(res), open(Path(a.out) / "breakdown.json", "w"), indent=1)
    print(f"rl_eval_stage1 ({verdict})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
