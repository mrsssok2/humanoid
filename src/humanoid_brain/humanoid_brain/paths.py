"""Repo-relative paths (host / source tree). In an installed workspace pass explicit paths instead."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
G1PL_URDF = REPO / "src/humanoid_description/urdf/upstream/g1_pl.urdf"
