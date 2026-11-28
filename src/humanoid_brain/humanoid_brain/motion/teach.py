"""Teach-mode post-processing of a recorded clip (pure Python + numpy): trim still start / end, zero-phase smoothing,
base_x / base_y relative to the first kept frame. The safety check on save is humanoid_safety.full_body_clip."""
from __future__ import annotations

import numpy as np

from humanoid_common.clip import Clip

_BASE_LIN = ("base_x", "base_y", "base_z")


def _moving(clip: Clip, still_rad_s, still_m_s):
    dt = np.diff(clip.times)
    v = np.abs(np.diff(clip.positions, axis=0)) / dt[:, None]
    lin = np.array([n in _BASE_LIN for n in clip.joint_names])
    return ((v[:, ~lin] > still_rad_s).any(axis=1)) | ((v[:, lin] > still_m_s).any(axis=1) if lin.any() else False)


def _smooth(x, w):
    """Zero-phase moving average (window w samples, edges padded with the end values)."""
    if w < 2:
        return x
    k = np.ones(w) / w
    pad = w // 2
    xp = np.concatenate([np.repeat(x[:1], pad, axis=0), x, np.repeat(x[-1:], w - 1 - pad, axis=0)])
    return np.column_stack([np.convolve(xp[:, j], k, mode="valid") for j in range(x.shape[1])])


def process_recording(clip: Clip, still_rad_s: float = 0.05, still_m_s: float = 0.02, smooth_s: float = 0.1) -> Clip:
    mv = _moving(clip, still_rad_s, still_m_s)
    if mv.sum() < 2:
        raise ValueError("no motion in the recording")
    first, last = int(np.argmax(mv)), int(len(mv) - 1 - np.argmax(mv[::-1])) + 1      # frame indices
    q = clip.positions[first:last + 1].copy()
    t = clip.times[first:last + 1] - clip.times[first]
    dt = float(np.median(np.diff(clip.times)))
    q = _smooth(q, max(1, int(round(smooth_s / dt))))
    for n in ("base_x", "base_y"):
        if n in clip.joint_names:
            j = clip.index(n)
            q[:, j] -= q[0, j]
    meta = {**clip.meta, "trimmed_s": [float(clip.times[first] - clip.times[0]), float(clip.times[-1] - clip.times[last])],
            "first_moving": _culprit(clip, first, still_rad_s, still_m_s),
            "last_moving": _culprit(clip, last - 1, still_rad_s, still_m_s)}
    return Clip(clip.joint_names, t, q, meta)


def _culprit(clip: Clip, i, still_rad_s, still_m_s):
    """Diagnostics: the channel moving fastest (relative to its stillness threshold) between frames i and i+1."""
    i = max(0, min(i, clip.n_frames - 2))
    v = np.abs(clip.positions[i + 1] - clip.positions[i]) / (clip.times[i + 1] - clip.times[i])
    thr = np.array([still_m_s if n in _BASE_LIN else still_rad_s for n in clip.joint_names])
    j = int(np.argmax(v / thr))
    return [clip.joint_names[j], float(v[j])]
