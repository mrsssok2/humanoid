"""Teach-mode recorder: collect timestamped joint samples (e.g. from camera mode) into a Clip."""
from __future__ import annotations

import numpy as np

from humanoid_common.clip import Clip


class ClipRecorder:
    def __init__(self, joint_names, min_frames: int = 2):
        self.joint_names = list(joint_names)
        self.min_frames = min_frames
        self._t, self._q = [], []

    def add(self, t: float, joints: dict) -> bool:
        """Append a sample; non-increasing timestamps are ignored (returns False). Missing joints raise."""
        if self._t and t <= self._t[-1]:
            return False
        self._q.append([float(joints[n]) for n in self.joint_names])
        self._t.append(float(t))
        return True

    def __len__(self):
        return len(self._t)

    def clear(self):
        self._t, self._q = [], []

    def to_clip(self, meta=None) -> Clip:
        if len(self._t) < self.min_frames:
            raise ValueError(f"recording too short ({len(self._t)} frames)")
        return Clip(self.joint_names, np.array(self._t), np.array(self._q), meta or {"source": "teach"})
