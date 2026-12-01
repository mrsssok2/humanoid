"""Reusing built stage-2 banks / CMU clips on a later rental (committed 2026-12-01 BEFORE the code): the first Vast run
spent ~1 h downloading + retargeting 701 CMU clips; a later run uploads the packed result instead.

Spec:
  humanoid_rl.stage2.reference.check_bank(bank, which, motion_set, dev_set): raises ValueError unless bank.split ==
      which, the bank is non-empty, and every segment's clip ID ("<clip>#<k>") is in split_ids(motion_set, which,
      dev_set) - so a bank built for another split, an older DEV set or another motion set is refused (a DEV or held-out
      clip can never reach training through a reused bank).
  scripts/check_bank.py BANK --split train|dev|heldout: the same check on a file (host venv); exit 0 = OK.
  scripts/cloud_run_stage2.sh:
    --banks TARBALL (default off): safely extracted into the run's banks/ before the bank stage, then checked with
        check_bank.py (train.npz as train, dev.npz as dev); a failed check stops the script before anything is billed
        for training. The bank stage then skips the builds.
    --cmu TARBALL (default off): safely extracted into BASE/cmu (only .bvh files); the fetch skips clips present.
    at the end: BASE/runs/stage2_banks_<variant>.tar.gz (banks/train.npz, dev.npz + their .json) and
        BASE/runs/cmu_clips.tar.gz (cmu/*.bvh), next to the results tarball, for the next run.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
MSET = yaml.safe_load(open(ROOT / "src/humanoid_rl/eval/stage2_motion_set.yaml"))
SCRIPT = ROOT / "scripts/cloud_run_stage2.sh"


def _bank(ids, split):
    from humanoid_rl.stage2.reference import MotionBank
    K, T = len(ids), 5
    return MotionBank(joints=np.zeros((K, T, 29), np.float32), root_vel=np.zeros((K, T, 3), np.float32),
                      height=np.zeros((K, T), np.float32), yaw_rate=np.zeros((K, T), np.float32),
                      keypoints=np.zeros((K, T, 8, 3), np.float32), length=np.full(K, T, np.int32),
                      level=np.ones(K, np.int32), category=np.zeros(K, np.int32), ids=np.array(ids), dt=0.02,
                      split=split)


def _ids():
    from humanoid_rl.stage2.reference import load_dev_set, split_ids
    dev = load_dev_set()
    return dev, split_ids(MSET, "train", dev_set=dev), split_ids(MSET, "dev", dev_set=dev), split_ids(MSET, "heldout")


def test_check_bank_accepts_its_split_and_refuses_everything_else():
    from humanoid_rl.stage2.reference import check_bank
    dev, tr, dv, ho = _ids()
    check_bank(_bank([f"{tr[0]}#0", f"{tr[0]}#1", f"{tr[5]}#0"], "train"), "train", MSET, dev)
    check_bank(_bank([f"{dv[0]}#0"], "dev"), "dev", MSET, dev)
    for bad, which in ((_bank([f"{tr[0]}#0"], "dev"), "train"),            # split tag mismatch
                       (_bank([f"{tr[0]}#0", f"{dv[0]}#0"], "train"), "train"),   # a DEV clip in a train bank
                       (_bank([f"{tr[0]}#0", f"{ho[0]}#0"], "train"), "train"),   # a held-out clip in a train bank
                       (_bank([f"{tr[0]}#0"], "dev"), "dev"),               # a train clip in a DEV bank
                       (_bank([f"{tr[0]}#0"], "unknown"), "train"),         # built before banks carried a split
                       (_bank(["99_99#0"], "train"), "train")):             # not in this motion set
        with pytest.raises(ValueError):
            check_bank(bad, which, MSET, dev)
    with pytest.raises(ValueError):
        check_bank(_bank([], "train"), "train", MSET, dev)                   # empty


def test_check_bank_cli(tmp_path):
    dev, tr, dv, ho = _ids()
    good, bad = tmp_path / "train.npz", tmp_path / "bad.npz"
    _bank([f"{tr[0]}#0"], "train").save(good)
    _bank([f"{tr[0]}#0", f"{dv[0]}#0"], "train").save(bad)
    run = lambda p, s: subprocess.run([sys.executable, str(ROOT / "scripts/check_bank.py"), str(p), "--split", s],  # noqa: E731
                                      capture_output=True, text=True)
    assert run(good, "train").returncode == 0
    r = run(bad, "train")
    assert r.returncode != 0 and dv[0] in (r.stdout + r.stderr)
    assert run(good, "dev").returncode != 0


def test_cloud_script_reuses_and_packs():
    s = SCRIPT.read_text()
    assert "--banks)" in s and "--cmu)" in s
    assert 'BANKS_TAR=""' in s and 'CMU_TAR=""' in s                        # default off
    assert s.count("safe_untar ") >= 3                                       # warm, banks, cmu all extracted safely
    assert 'check_bank.py "$S/banks/train.npz" --split train' in s
    assert 'check_bank.py "$S/banks/dev.npz" --split dev' in s
    assert s.index("check_bank.py") < s.index("bank train --split train")    # checked before the bank stage
    assert "stage2_banks_$VARIANT.tar.gz" in s and "cmu_clips.tar.gz" in s
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0
