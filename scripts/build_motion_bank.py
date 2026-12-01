#!/usr/bin/env python3
"""Stage-2 motion bank from the CMU motion set (local / Drive / pod volume only - NEVER commit the output).

    python scripts/build_motion_bank.py OUT.npz --split train|dev|heldout [--fetch] [--model stock|gplus]
           [--cmu-dir data/mocap/cmu] [--max-s 10] [--max-per-category N] [--categories walk,turn]

--split train never contains a held-out or DEV clip (motion-set guard; DEV = src/humanoid_rl/eval/dev_stage2.yaml);
--split dev holds the DEV clips, each under the category that selected it. The bank records its split. Each clip is assigned its HARDEST category (curriculum
level). --fetch downloads only the listed clip files from the CMU BVH mirror (licence: docs/rl_phase2_plan.md section 6).
--model stock = Playground's G1 (training; needs the training venv), gplus = our G1+ MJCF (31 -> 29 joints, no neck).
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_rl", "humanoid_common", "humanoid_safety", "humanoid_teleop")]
from humanoid_rl.stage2.reference import categories_of, categories_of_dev, load_dev_set, split_ids  # noqa: E402

MIRROR = "https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data"


def load_model(kind):
    import mujoco
    if kind == "gplus":
        return mujoco.MjModel.from_xml_path(str(ROOT / "src/humanoid_description/mjcf/g1_plus.xml"))
    from mujoco_playground._src import mjx_env
    from mujoco_playground._src.locomotion.g1 import base, g1_constants
    mjx_env.ensure_menagerie_exists()
    return mujoco.MjModel.from_xml_string(g1_constants.FEET_ONLY_FLAT_TERRAIN_XML.read_text(), assets=base.get_assets())


MSET_F = ROOT / "src/humanoid_rl/eval/stage2_motion_set.yaml"


def clip_ids(split, motion_set=None, dev_set=None):
    """The clip IDs a bank of this split holds: train = motion-set train minus the DEV set; dev; heldout."""
    motion_set = motion_set or yaml.safe_load(open(MSET_F))
    return split_ids(motion_set, split, dev_set=dev_set or load_dev_set())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--split", required=True, choices=["train", "dev", "heldout"])
    ap.add_argument("--motion-set", default=str(MSET_F))
    ap.add_argument("--cmu-dir", default=str(ROOT / "data/mocap/cmu"))
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--model", default="stock", choices=["stock", "gplus"])
    ap.add_argument("--max-s", type=float, default=10.0)
    ap.add_argument("--max-per-category", type=int, default=None)
    ap.add_argument("--categories", default=None)
    a = ap.parse_args()
    from humanoid_rl.mocap.bvh import parse
    from humanoid_rl.mocap.retarget_clip import MocapConfig, bvh_to_clip
    from humanoid_rl.stage2.bank_build import build_bank
    mset = yaml.safe_load(open(a.motion_set))
    dev_set = load_dev_set()
    ids = clip_ids(a.split, mset, dev_set)
    cat_level = {c: v["level"] for c, v in mset["categories"].items()}
    want = set(a.categories.split(",")) if a.categories else None
    per_cat, items, missing = {}, [], []
    model = load_model(a.model)
    names = [model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] == 3]     # hinge joints, model order
    names = [n for n in names if not n.startswith("neck")]
    cmu = Path(a.cmu_dir)
    cmu.mkdir(parents=True, exist_ok=True)
    for cid in ids:
        cats = categories_of_dev(dev_set, cid) if a.split == "dev" else categories_of(mset, cid, a.split)
        cat = max(cats, key=lambda c: cat_level[c])
        if want and cat not in want:
            continue
        if a.max_per_category and per_cat.get(cat, 0) >= a.max_per_category:
            continue
        f = cmu / f"{cid}.bvh"
        if not f.exists() and a.fetch:
            subj = int(cid.split("_")[0])
            try:
                urllib.request.urlretrieve(f"{MIRROR}/{subj:03d}/{cid}.bvh", f)
            except Exception as e:  # noqa: BLE001
                missing.append((cid, str(e)))
                continue
        if not f.exists():
            missing.append((cid, "not fetched"))
            continue
        try:
            clip = bvh_to_clip(parse(f.read_text()), MocapConfig(drop_first_frame=True))
        except Exception as e:  # noqa: BLE001
            missing.append((cid, f"retarget: {e}"))
            continue
        items.append((cid, clip, cat, cat_level[cat]))
        per_cat[cat] = per_cat.get(cat, 0) + 1
    bank, rep = build_bank(items, model, names, max_s=a.max_s)
    bank.split = a.split
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    bank.save(a.out)
    summary = {"split": a.split, "model": a.model, "segments": int(len(bank.ids)), "T": int(bank.joints.shape[1]),
               "clips_kept": len(rep["kept"]), "per_category": per_cat, "dropped_hops": rep["dropped_hops"],
               "errors": rep["errors"][:20], "missing": missing[:20], "n_missing": len(missing),
               "size_mb": round(Path(a.out).stat().st_size / 1e6, 1)}
    Path(a.out).with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print("local / Drive / pod volume only - never commit")


if __name__ == "__main__":
    sys.exit(main())
