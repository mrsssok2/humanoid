"""Clip bank builder (unit tests, with the code): slowed under the caps, in range, fixed length; held-out subjects."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("bank", Path(__file__).resolve().parents[3] / "scripts/build_clip_bank.py")
bank = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bank)


def test_bank_under_caps_and_in_range():
    from humanoid_common.clip import Clip
    from humanoid_rl.disturbance import UPPER_BODY, Limits
    names = [n for n in UPPER_BODY if not n.startswith("neck")]
    L = Limits(names)
    t = np.arange(0, 3, 1 / 30)
    q = np.zeros((len(t), 2))
    q[:, 0] = -1.5 * np.sin(2 * np.pi * 2 * t)            # fast shoulder: must be slowed
    q[:, 1] = 2.0                                          # elbow beyond its limit: must be clipped
    b = bank.bank_from_clips([Clip(["left_shoulder_pitch_joint", "left_elbow_joint"], t, q, {})], names, 250, 0.02)
    assert b.ndim == 3 and b.shape[1:] == (250, 17)
    assert np.all(b >= L.lo - 1e-9) and np.all(b <= L.hi + 1e-9)
    v = np.abs(np.diff(b, axis=1)) / 0.02
    assert np.all(v <= L.caps + 1e-6)


def test_heldout_subject_parsing():
    assert bank.subject_of(Path("35_01.bvh")) == "35" and bank.subject_of(Path("08_01.bvh")) == "8"
    assert bank.subject_of(Path("16_11.bvh")) in ("16",)
