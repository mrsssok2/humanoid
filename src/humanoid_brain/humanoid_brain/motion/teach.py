"""Teach-mode post-processing of a recorded clip (pure Python + numpy): trim still start / end, zero-phase smoothing,
base_x / base_y relative to the first kept frame. The safety check on save is humanoid_safety.full_body_clip."""
from __future__ import annotations

import numpy as np

from humanoid_common.clip import Clip

_BASE_LIN = ("base_x", "base_y", "base_z")


def _leg_tau():
    try:
        from humanoid_teleop.retarget.legs import load_legs_config
        return load_legs_config().tau_s
    except Exception:  # noqa: BLE001
        return 0.0


def _unfiltered(clip: Clip, tau):
    """Leg channels with the teleop first-order low-pass undone (x + tau dx/dt): an exponential settle becomes still
    (INC-0035: trailing knee 0.057 rad/s 0.4 s after the demo kept the clip 'moving')."""
    q = clip.positions.copy()
    if tau > 0 and clip.n_frames > 2:
        for j, n in enumerate(clip.joint_names):
            if "hip" in n or "knee" in n or "ankle" in n:
                q[:, j] = q[:, j] + tau * np.gradient(q[:, j], clip.times)
    return q


def _moving(clip: Clip, still_rad_s, still_m_s, still_fraction=0.0, leg_tau_s=None):
    """Frame i moving if some channel (legs: unfiltered, see _unfiltered) is faster than its threshold
    (max(absolute, still_fraction x its peak speed); still_fraction 0 = absolute only)."""
    dt = np.diff(clip.times)
    tau = _leg_tau() if leg_tau_s is None else leg_tau_s
    v = np.abs(np.diff(_unfiltered(clip, tau), axis=0)) / dt[:, None]
    lin = np.array([n in _BASE_LIN for n in clip.joint_names])
    thr = np.where(lin, still_m_s, still_rad_s)
    thr = np.maximum(thr, still_fraction * v.max(axis=0))
    return (v > thr).any(axis=1)


def _smooth(x, w):
    """Zero-phase moving average (window w samples, edges padded with the end values)."""
    if w < 2:
        return x
    k = np.ones(w) / w
    pad = w // 2
    xp = np.concatenate([np.repeat(x[:1], pad, axis=0), x, np.repeat(x[-1:], w - 1 - pad, axis=0)])
    return np.column_stack([np.convolve(xp[:, j], k, mode="valid") for j in range(x.shape[1])])


def process_recording(clip: Clip, still_rad_s: float = 0.05, still_m_s: float = 0.02, smooth_s: float = 0.1,
                      still_fraction: float = 0.0, leg_tau_s: float | None = None) -> Clip:
    mv = _moving(clip, still_rad_s, still_m_s, still_fraction, leg_tau_s)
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
