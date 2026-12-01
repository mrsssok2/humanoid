#!/usr/bin/env python3
"""Review a downloaded stage-1 PILOT SWEEP tarball (cloud_run_stage1.sh --variants ...). Host .venv (numpy + yaml):

    .venv/bin/python -I scripts/rl_review_sweep.py /mnt/c/Users/mahadev/Downloads/sweep_v4a_v4b_v4c.tar.gz

1. Unpacks into its OWN NEW folder (default rl_runs/review/<name>_<time>; refuses an existing one). The archive is
   untrusted: every member must be a plain file or folder with a relative path and no '..' (else nothing is extracted).
2. Hashes: sha256 of the tarball (TARBALL.sha256) and of every extracted file (SHA256SUMS), printed + saved, so later
   analysis can be checked against exactly what came off the box. The box wrote no hash list of its own: these are
   the reference from now on, not a check against the box.
3. Per pilot: every quick DEV probe (24 episodes per checkpoint), the early-stop reason, the exported checkpoint, the
   full DEV eval (196 episodes). Ranking RECOMPUTED with eval_stage1_core.rank_key and compared with sweep.json.
4. The winner's full run: its probes, its DEV eval vs v3's DEV eval (rl_runs/stage1_v3_colab) and the thresholds.
Held-out: never opened. An eval_heldout folder in the tarball is only reported as present.
"""
import argparse
import hashlib
import json
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_rl", "humanoid_common", "humanoid_safety")]
from humanoid_rl import eval_stage1_core as core            # noqa: E402  (numpy + yaml only at import)

V3_DEV = ROOT / "rl_runs/stage1_v3_colab/stage1_v3/eval_dev/result.json"
KEYS = ("falls", "vx", "vy", "wz", "drift", "ub", "n_fail")


def sha256(p: Path):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def safe_extract(tar: Path, out: Path):
    with tarfile.open(tar) as t:
        members = t.getmembers()
        bad = [m.name for m in members if not (m.isfile() or m.isdir()) or m.name.startswith("/")
               or ".." in Path(m.name).parts]
        if bad:
            sys.exit(f"unsafe archive members (nothing extracted): {bad[:5]}")
        out.mkdir(parents=True)
        t.extractall(out, filter="data")


def summary(result_json: Path):
    r = json.loads(result_json.read_text())
    return core.summary({k: (v["pass"], v["value"]) for k, v in r["checks"].items()}), r.get("verdict")


def fmt(s):
    return "  ".join(f"{k}={s[k]:.4f}" if isinstance(s.get(k), float) else f"{k}={s.get(k)}" for k in KEYS)


def show_run(run: Path, title):
    print(f"\n=== {title} ({run.name}) ===")
    done = json.loads((run / "DONE").read_text()) if (run / "DONE").exists() else None
    if done is None:
        print("  NO DONE: this run did not finish")
    probes = run / "probe.jsonl"
    rows = [json.loads(l) for l in probes.read_text().splitlines() if l.strip()] if probes.exists() else []
    print(f"  quick DEV probes (24 episodes each, step 0 = warm start): {len(rows)}")
    for r in rows:
        print(f"    step {r['step']:>11}  {fmt(r)}  ckpt {Path(str(r.get('ckpt'))).name}")
    if done is not None:
        print(f"  early_stop: {done.get('early_stop')}")
        print(f"  exported_from: {Path(str(done.get('exported_from'))).name if done.get('exported_from') else 'final params'}"
              f"   best_probe step: {(done.get('best_probe') or {}).get('step')}")
    if (run / "eval_heldout").exists():
        print("  eval_heldout present: NOT opened (held-out waits for the user's review)")
    res = run / "eval_dev/result.json"
    if not res.exists():
        print("  NO DEV eval result")
        return None
    s, verdict = summary(res)
    print(f"  FULL DEV eval (196 episodes): {fmt(s)}   [{verdict}]")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tarball")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tar = Path(a.tarball).expanduser().resolve()
    name = tar.name.removesuffix(".tar.gz")
    out = Path(a.out) if a.out else ROOT / "rl_runs/review" / f"{name}_{time.strftime('%Y%m%dT%H%M%S')}"
    if out.exists():
        sys.exit(f"{out} exists: the review always unpacks into a NEW folder")
    th = core.load_sets(True)[0]
    tsha = sha256(tar)
    safe_extract(tar, out)
    (out / "TARBALL.sha256").write_text(f"{tsha}  {tar.name}\n")
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name not in ("SHA256SUMS", "TARBALL.sha256"))
    (out / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(out)}\n" for p in files))
    print(f"tarball sha256 {tsha}  ({tar.stat().st_size:,} bytes)\nunpacked -> {out}  ({len(files)} files, "
          f"hashes in {out / 'SHA256SUMS'})")

    states = list(out.rglob("sweep.json"))
    if len(states) != 1:
        sys.exit(f"expected one sweep.json, found {len(states)}")
    root = states[0].parent
    state = json.loads(states[0].read_text())
    commits = {p.read_text().strip() for p in root.rglob("repo_commit.txt")}
    print(f"repo commit(s) on the box: {sorted(commits)}")
    for c in sorted(out.rglob("cost.txt")):
        print(f"speed test / projection ({c.parent.name}):\n  " + "\n  ".join(c.read_text().strip().splitlines()))

    pilots = {v: show_run(root / f"pilot_{v}", f"pilot {v}") for v in state["variants"]}
    order = sorted((v for v, s in pilots.items() if s), key=lambda v: (core.rank_key(pilots[v], th), v))
    print("\n=== RANKING (full DEV evals; rank key = failed checks, falls, sum of metric / threshold) ===")
    for v in order:
        print(f"  {v}: rank key {core.rank_key(pilots[v], th)}")
    if order:
        same = order == state.get("ranking") and order[0] == state.get("winner")
        print(f"WINNER {order[0]}  ({'matches sweep.json' if same else 'DIFFERS from sweep.json: ' + str(state.get('ranking'))})")

    full = state.get("full")
    if not full:
        print("\nno full run in sweep.json (stage full not finished)")
    else:
        v = full["variant"]
        s = show_run(root / f"full_{v}", f"FULL {v}")
        if s and V3_DEV.exists():
            v3, _ = summary(V3_DEV)
            t = th["upper_body_disturbance"]
            lim = dict(falls=0, vx=t["vx_rms_max_m_s"], vy=t["vy_rms_max_m_s"], wz=t["wz_rms_max_rad_s"],
                       drift=t["stand_drift_max_m"], ub=t["upper_body_tracking_rms_max_rad"], n_fail=0)
            print(f"\n=== FULL {v} vs v3 (DEV, from-rest stand definition) ===")
            print(f"  {'':7}{'v3':>9}{v:>9}{'limit':>9}")
            for k in KEYS:
                f = lambda x: f"{x:9.4f}" if isinstance(x, float) else f"{str(x):>9}"
                print(f"  {k:7}{f(v3[k])}{f(s[k])}{f(lim[k])}")
        elif s:
            print(f"  (no local v3 DEV result at {V3_DEV}: comparison skipped)")
    print("\nheld-out: NOT opened (DEV only until the user has reviewed this)")


if __name__ == "__main__":
    main()
