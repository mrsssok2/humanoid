"""Motion clip: a joint-space trajectory (pure numpy)."""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np


@dataclass(eq=False)
class Clip:
    """joint_names (J,), times (N,) seconds starting at 0 and strictly increasing, positions (N, J) rad.
    Construction validates and copies; times are re-based so the first sample is t = 0."""
    joint_names: list
    times: np.ndarray
    positions: np.ndarray
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.joint_names = [str(n) for n in self.joint_names]
        if len(set(self.joint_names)) != len(self.joint_names):
            raise ValueError("duplicate joint names")
        t = np.array(self.times, dtype=float).reshape(-1)
        q = np.array(self.positions, dtype=float)
        if q.ndim != 2 or q.shape != (len(t), len(self.joint_names)):
            raise ValueError(f"positions shape {q.shape} != ({len(t)}, {len(self.joint_names)})")
        if len(t) < 1:
            raise ValueError("empty clip")
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(q))):
            raise ValueError("non-finite times or positions")
        if len(t) > 1 and not np.all(np.diff(t) > 0):
            raise ValueError("times must be strictly increasing")
        self.times = t - t[0]
        self.positions = q
        self.meta = dict(self.meta or {})

    @property
    def n_frames(self) -> int:
        return len(self.times)

    @property
    def duration(self) -> float:
        return float(self.times[-1])

    @property
    def dt(self) -> float:
        """Median sample period (1/30 s for a single-frame clip)."""
        return float(np.median(np.diff(self.times))) if self.n_frames > 1 else 1 / 30

    def index(self, name: str) -> int:
        return self.joint_names.index(name)

    def sample(self, t) -> np.ndarray:
        """Linear interpolation; clamps outside [0, duration]. Scalar t -> (J,), array t -> (len(t), J)."""
        ts = np.atleast_1d(np.asarray(t, float))
        out = np.column_stack([np.interp(ts, self.times, self.positions[:, j]) for j in range(len(self.joint_names))])
        return out[0] if np.ndim(t) == 0 else out

    def replace(self, times=None, positions=None, joint_names=None, meta=None) -> "Clip":
        return Clip(self.joint_names if joint_names is None else joint_names,
                    self.times if times is None else times,
                    self.positions if positions is None else positions,
                    self.meta if meta is None else meta)

    def reorder(self, names) -> "Clip":
        names = list(names)
        if set(names) != set(self.joint_names):
            raise ValueError("joint sets differ")
        idx = [self.index(n) for n in names]
        return self.replace(positions=self.positions[:, idx], joint_names=names)

    # --- serialisation (no pickle: loadable with allow_pickle=False)
    def to_npz_bytes(self) -> bytes:
        buf = io.BytesIO()
        np.savez(buf, times=self.times, positions=self.positions, joint_names=np.array(self.joint_names, dtype=str))
        return buf.getvalue()

    @classmethod
    def from_npz_bytes(cls, b: bytes, meta=None) -> "Clip":
        with np.load(io.BytesIO(b), allow_pickle=False) as z:
            return cls(list(z["joint_names"]), z["times"], z["positions"], meta or {})
