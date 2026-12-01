#!/usr/bin/env python3
"""Stage-1 PILOT SWEEP (GPU: Colab / rented box): several variants trained SHORT, a DEV eval of each, only the best
gets the full run. RESUMABLE at every stage: re-run the same command after a disconnect.

    python scripts/rl_sweep_stage1.py --root DRIVE/humanoid_rl/sweep_v4 --variants v4a,v4b,v4c \
        --init-from DRIVE/humanoid_rl/stage1_v3 [--pilot-steps 20e6] [--full-steps 120e6] [--num-envs 2048] \
        [--stage pilots|full|all]

  pilots : each variant -> ROOT/pilot_<v>  (rl_train_stage1 --probe --early-stop, --pilot-steps, warm start
           --init-from), then the FULL DEV eval (196 episodes, from-rest stand definition) -> ROOT/pilot_<v>/eval_dev.
           Ranking (eval_stage1_core.rank_key): fewest failed DEV checks, then fewest falls, then the summed
           metric / threshold ratios. ROOT/sweep.json records every pilot + the winner.
  full   : the winner only -> ROOT/full_<v>, warm-started from the winner's BEST probed pilot checkpoint, for
           --full-steps (with --probe --early-stop), then the full DEV eval -> ROOT/full_<v>/eval_dev.
DEV only: the held-out set is never touched here (no flag for it). Thresholds: docs/rl_phase2_thresholds.yaml, unchanged.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT_DIR / f"src/{p}") for p in ("humanoid_rl", "humanoid_common", "humanoid_safety")]
from humanoid_rl import eval_stage1_core as core            # noqa: E402  (numpy + yaml only at import)
from humanoid_rl.train.variants import VARIANTS              # noqa: E402


def summary_of_eval(result_json: Path):
    r = json.loads(result_json.read_text())
    checks = {k: (v["pass"], v["value"]) for k, v in r["checks"].items()}
    return core.summary(checks)


def rank(pilots, th):
    """pilots: {variant: summary or None}. Returns variants best first (unevaluated pilots last)."""
    done = [v for v, s in pilots.items() if s is not None]
    return sorted(done, key=lambda v: (core.rank_key(pilots[v], th), v))


def best_checkpoint(run_dir: Path):
    """The checkpoint the run exported (DONE: exported_from / best_probe), else its newest."""
    d = json.loads((run_dir / "DONE").read_text())
    if d.get("exported_from"):
        return d["exported_from"]
    if d.get("best_probe") and d["best_probe"].get("ckpt"):
        return d["best_probe"]["ckpt"]
    sys.path.insert(0, str(ROOT_DIR / "scripts"))
    import rl_train_stage1 as t
    return t.newest_checkpoint(run_dir)


def sh(cmd, log: Path):
    print("$", " ".join(map(str, cmd)), flush=True)
    with log.open("a") as f:
        p = subprocess.Popen(list(map(str, cmd)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            f.write(line)
            if any(k in line for k in ("'step'", "'probe'", "early_stop", "init_from", "exported", "Error", "PASS ",
                                       "FAIL ", "rl_eval")):
                print(line.rstrip()[:200], flush=True)
        return p.wait()


def train(run: Path, variant, init, steps, a, evals):
    cmd = [sys.executable, ROOT_DIR / "scripts/rl_train_stage1.py", "--ckpt-dir", run, "--variant", variant,
           "--timesteps", int(steps), "--num-envs", a.num_envs, "--probe", "--early-stop"]
    if a.test_tiny:                                  # CPU pipeline test only: toy sizes, short probe episodes
        cmd += ["--cpu-tiny", "--probe-episode-s", "0.5"]
    else:
        cmd += ["--num-evals", int(evals)]
    if init:
        cmd += ["--init-from", init]
    run.mkdir(parents=True, exist_ok=True)
    if sh(cmd, run / "train.log") != 0 or not (run / "DONE").exists():
        sys.exit(f">>> training {run} did not finish: re-run this command to resume <<<")


def dev_eval(run: Path, variant, a):
    res = run / "eval_dev/result.json"
    if not res.exists():
        tiny = ["--profiles", "dev_none", "--commands", "dev_stand,dev_fwd", "--episodes", "1", "--episode-s", "3"] \
            if a.test_tiny else []
        sh([sys.executable, ROOT_DIR / "scripts/rl_eval_stage1.py", run / "eval_dev", "--dev", "--variant", variant,
            "--stand-start", "rest", "--policy", run / "export/policy.json", *tiny], run / "eval_dev.log")
    return summary_of_eval(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--variants", required=True, help="comma list, e.g. v4a,v4b,v4c")
    ap.add_argument("--init-from", required=True, help="warm start of every pilot (run dir or checkpoint folder)")
    ap.add_argument("--pilot-steps", type=float, default=20e6)
    ap.add_argument("--full-steps", type=float, default=120e6)
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--pilot-evals", type=int, default=8, help="checkpoints / probes per pilot (every 2.5M at 20M)")
    ap.add_argument("--full-evals", type=int, default=20, help="checkpoints / probes in the winner's full run")
    ap.add_argument("--stage", default="all", choices=["pilots", "full", "all"])
    ap.add_argument("--test-tiny", action="store_true", help=argparse.SUPPRESS)   # CPU pipeline test only
    a = ap.parse_args()
    variants = a.variants.split(",")
    bad = [v for v in variants if v not in VARIANTS]
    if bad or len(set(variants)) != len(variants):
        sys.exit(f"unknown / repeated variants {bad or variants}; known: {VARIANTS}")
    root = Path(a.root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    th = core.load_sets(True)[0]
    state_f = root / "sweep.json"
    state = json.loads(state_f.read_text()) if state_f.exists() else {}
    if state.get("variants", variants) != variants or state.get("init_from", str(a.init_from)) != str(a.init_from):
        sys.exit(f"{state_f} belongs to another sweep ({state.get('variants')} from {state.get('init_from')}): use a new --root")
    state.update(variants=variants, init_from=str(a.init_from), pilot_steps=a.pilot_steps, full_steps=a.full_steps)
    state.setdefault("pilots", {})

    def save():
        state_f.write_text(json.dumps(state, indent=1))

    if a.stage in ("pilots", "all"):
        for v in variants:
            run = root / f"pilot_{v}"
            if not (run / "DONE").exists():
                train(run, v, a.init_from, a.pilot_steps, a, evals=a.pilot_evals)
            state["pilots"][v] = {"dev": dev_eval(run, v, a), "ckpt": best_checkpoint(run),
                                  "early_stop": json.loads((run / "DONE").read_text()).get("early_stop")}
            save()
        order = rank({v: state["pilots"][v]["dev"] for v in variants}, th)
        state["ranking"] = order
        state["winner"] = order[0]
        save()
        print("\nPILOT DEV RESULTS (best first):")
        for v in order:
            print(f"  {v}: {state['pilots'][v]['dev']}  early_stop={state['pilots'][v]['early_stop']}")
        print(f"WINNER: {state['winner']}")
    if a.stage in ("full", "all"):
        if "winner" not in state:
            sys.exit("no pilot ranking yet: run --stage pilots first")
        v = state["winner"]
        run = root / f"full_{v}"
        if not (run / "DONE").exists():
            train(run, v, state["pilots"][v]["ckpt"], a.full_steps, a, evals=a.full_evals)
        state["full"] = {"variant": v, "dev": dev_eval(run, v, a), "export": str(run / "export/policy.json"),
                         "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
        save()
        print(f"\nFULL RUN {v} DEV: {state['full']['dev']}  (DEV only; held-out waits for review)")


if __name__ == "__main__":
    main()
