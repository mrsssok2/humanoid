"""Day-1 metrics (pure numpy): tracking error with lag search, latency percentiles."""
from __future__ import annotations

import numpy as np


def tracking_error(t_cmd, q_cmd, t_state, q_state, max_lag_s: float = 0.3):
    """state(t) ~ cmd(t - lag). Searches lag in [0, max_lag] at the state sample period; returns the best."""
    t_cmd, t_state = np.asarray(t_cmd, float), np.asarray(t_state, float)
    q_cmd, q_state = np.atleast_2d(np.asarray(q_cmd, float)), np.atleast_2d(np.asarray(q_state, float))
    if q_cmd.shape[0] != len(t_cmd):
        q_cmd = q_cmd.T
    if q_state.shape[0] != len(t_state):
        q_state = q_state.T
    dt = float(np.median(np.diff(t_state))) if len(t_state) > 1 else 0.01
    lags = np.arange(0.0, max_lag_s + 1e-9, dt) if max_lag_s > 0 else np.array([0.0])
    best = None
    for lag in lags:
        tq = t_state - lag
        m = (tq >= t_cmd[0]) & (tq <= t_cmd[-1])
        if m.sum() < 2:
            continue
        ref = np.column_stack([np.interp(tq[m], t_cmd, q_cmd[:, j]) for j in range(q_cmd.shape[1])])
        e = np.degrees(np.abs(q_state[m] - ref))
        rms = float(np.sqrt(np.mean(e ** 2)))
        if best is None or rms < best["rms_deg"] - 1e-12:
            best = {"rms_deg": rms, "max_deg": float(e.max()), "lag_s": float(lag), "n": int(m.sum())}
    return best or {"rms_deg": float("nan"), "max_deg": float("nan"), "lag_s": float("nan"), "n": 0}


def percentiles(values):
    a = np.asarray(list(values), float)
    if a.size == 0:
        return {"p50": float("nan"), "p95": float("nan"), "p99": float("nan"), "max": float("nan"), "n": 0}
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)),
            "max": float(a.max()), "n": int(a.size)}
