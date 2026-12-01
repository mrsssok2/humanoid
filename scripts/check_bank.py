#!/usr/bin/env python3
"""Check a (reused) stage-2 motion bank before training / eval: its split tag, and that every segment's clip belongs to
that split of the CURRENT motion set + DEV set (reference.check_bank). Host venv (numpy + yaml).

    python scripts/check_bank.py BANK.npz --split train|dev|heldout        # exit 0 = OK
"""
import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_rl", "humanoid_common")]
from humanoid_rl.stage2.reference import MotionBank, check_bank, load_dev_set  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bank")
    ap.add_argument("--split", required=True, choices=["train", "dev", "heldout"])
    a = ap.parse_args()
    bank = MotionBank.load(a.bank)
    mset = yaml.safe_load(open(ROOT / "src/humanoid_rl/eval/stage2_motion_set.yaml"))
    try:
        check_bank(bank, a.split, mset, load_dev_set())
    except ValueError as e:
        sys.exit(f"BANK REFUSED {a.bank}: {e}")
    print(f"bank OK {a.bank}: split {bank.split}, {len(bank.ids)} segments, "
          f"{len({str(s).split('#')[0] for s in bank.ids})} clips")


if __name__ == "__main__":
    main()
