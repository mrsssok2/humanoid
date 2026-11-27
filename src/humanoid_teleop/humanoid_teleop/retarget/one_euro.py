"""One Euro filter (Casiez, Roussel, Vogel, CHI 2012): adaptive low-pass for noisy live signals.

Low cutoff when the signal is slow (kills jitter), higher cutoff when it moves fast (cuts lag).
Works on scalars or numpy arrays (element-wise).
"""
from __future__ import annotations

import math

import numpy as np


def _alpha(cutoff, dt):
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.3, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self._x = None
        self._dx = None
        self._t = None

    def __call__(self, x, t: float):
        x = np.asarray(x, float)
        if self._x is None:
            self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t
            return x.copy() if x.ndim else float(x)
        dt = t - self._t
        if dt <= 1e-6:  # duplicate / out-of-order timestamp: hold, never divide by ~0
            return self._x.copy() if self._x.ndim else float(self._x)
        dx = (x - self._x) / dt
        self._dx = self._dx + _alpha(self.d_cutoff, dt) * (dx - self._dx)
        cutoff = self.min_cutoff + self.beta * np.abs(self._dx)
        tau = 1.0 / (2.0 * np.pi * cutoff)
        a = 1.0 / (1.0 + tau / dt)
        self._x = self._x + a * (x - self._x)
        self._t = t
        return self._x.copy() if self._x.ndim else float(self._x)
