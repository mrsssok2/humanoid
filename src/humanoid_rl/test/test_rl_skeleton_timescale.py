"""Clips are slowed to stay under the safety.yaml speed caps (user decision 2026-11-29; unit test with the code)."""
from __future__ import annotations

import numpy as np

from humanoid_common.clip import Clip
from humanoid_rl.mocap.retarget_clip import min_time_scale


def test_min_time_scale_brings_peak_under_caps():
    t = np.arange(0, 1.0, 1 / 30)
    q = np.stack([np.sin(2 * np.pi * 2 * t) * 0.8, np.zeros_like(t)], axis=1)     # knee peak ~10 rad/s
    c = Clip(["left_knee_joint", "base_x"], t, q, {})
    s = min_time_scale(c)
    assert s > 1.0
    slowed = Clip(c.joint_names, t * s, q, {})
    v = np.abs(np.diff(slowed.positions[:, 0])) / np.diff(slowed.times)
    assert v.max() <= 0.9 * 6.0 + 1e-9                      # legs knee cap 6 rad/s, 10 % margin
    assert min_time_scale(slowed) == 1.0
