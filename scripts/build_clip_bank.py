#!/usr/bin/env python3
"""Upper-body disturbance clip bank for training (legs-only design): CMU BVH (TRAINING subjects only) -> G1 retarget
(our code) -> upper-body channels -> slowed under the safety.yaml caps -> resampled at the env dt -> fixed-length
segments. Output: npz {"upper_body": (K, T, n), "names": [...], "sources": [...]} - local / Drive only, never committed.

    python scripts/build_clip_bank.py data/mocap/cmu OUT.npz [--seconds 10] [--dt 0.02] [--stock-g1]
Held-out subjects (disturbance.HELDOUT_CMU_SUBJECTS) are refused.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_rl", "humanoid_common", "humanoid_safety", "humanoid_teleop")]
from humanoid_rl.disturbance import HELDOUT_CMU_SUBJECTS, UPPER_BODY, Limits  # noqa: E402


def subject_of(path: Path) -> str:
    return path.stem.split("_")[0].lstrip("0") or "0"


def bank_from_clips(clips, names, T, dt):
    """clips: humanoid_common Clip list -> (K, T, len(names)): slowed under the caps, resampled, cut into T-step pieces
    (the last piece of a clip is padded with its final frame); joints a clip lacks hold the default pose."""
    from humanoid_rl.mocap.retarget_clip import min_time_scale
    L = Limits(names)
    out = []
    for c in clips:
        s = min_time_scale(c)
        t_new = np.arange(0.0, c.times[-1] * s, dt)
        f = np.stack([np.interp(t_new, c.times * s, c.positions[:, c.joint_names.index(n)]) if n in c.joint_names
                      else np.full(len(t_new), L.default[j]) for j, n in enumerate(names)], 1)
        f = np.clip(f, L.lo, L.hi)
        for k in range(0, len(f), T):
            piece = f[k:k + T]
            if len(piece) < T // 2:
                continue
            out.append(np.concatenate([piece, np.repeat(piece[-1:], T - len(piece), 0)]))
    return np.stack(out) if out else np.zeros((0, T, len(names)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bvh_dir")
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--stock-g1", action="store_true", help="17 joints (no neck), for the Playground stock G1")
    a = ap.parse_args()
    from humanoid_rl.mocap.bvh import parse
    from humanoid_rl.mocap.retarget_clip import MocapConfig, bvh_to_clip
    names = [n for n in UPPER_BODY if not (a.stock_g1 and n.startswith("neck"))]
    files = sorted(Path(a.bvh_dir).glob("*.bvh"))
    held = [f for f in files if subject_of(f) in HELDOUT_CMU_SUBJECTS]
    files = [f for f in files if subject_of(f) not in HELDOUT_CMU_SUBJECTS]
    print(f"{len(files)} training clips; {len(held)} held-out clips skipped (subjects {HELDOUT_CMU_SUBJECTS})")
    clips = []
    for f in files:
        try:
            clips.append(bvh_to_clip(parse(f.read_text()), MocapConfig(drop_first_frame=True)))
        except Exception as e:  # noqa: BLE001
            print(f"skip {f.name}: {e}")
    bank = bank_from_clips(clips, names, int(round(a.seconds / a.dt)), a.dt)
    np.savez_compressed(a.out, upper_body=bank.astype(np.float32), names=np.array(names),
                        sources=np.array([f.name for f in files]))
    print(f"bank {bank.shape} -> {a.out} (local / Drive only; never commit)")


if __name__ == "__main__":
    sys.exit(main())
