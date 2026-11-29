#!/usr/bin/env python3
"""Generate src/humanoid_description/mjcf/g1_plus.xml (RL phase 2, MuJoCo) from the upstream G1+ URDF + safety.yaml.
    .venv/bin/python scripts/gen_mjcf.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/humanoid_common"), str(ROOT / "src/humanoid_rl")]
from humanoid_rl.mjcf import write  # noqa: E402

print(write())
