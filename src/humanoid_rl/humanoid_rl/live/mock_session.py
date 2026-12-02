"""Version A mock live session runner (pure; no ROS). Reference frames -> LivePolicyLoop -> RLGate -> sim, ticked as the
live nodes tick them (policy node -> safety node -> MuJoCo sim node), in one process. Thresholds:
src/humanoid_rl/eval/live_mock_thresholds.yaml (pre-registered). The operator is STOOD IN for by DEV mocap clips."""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

PASSED = ("ok", "clamped", "rate_limited")
SETTLE_TOL = 0.05


@dataclass
class SegOut:
    steps: int
    n_ref: int
    fell: bool
    completion: float
    violations: int
    track_after_stop: int
    settle_s: float | None
    gate_counts: dict
    lat_ms: list
    xy: list = field(default_factory=list)
    qs: list = field(default_factory=list)


def run_segment(sim, loop, gate, names, frames, limits, caps, rate_hz=50.0, n_steps=None, stop_at=None, default=None,
                still_qd=None):
    dt = 1.0 / rate_hz
    n = len(frames) if n_steps is None else n_steps
    st = sim.state()
    prev = {nm: float(v) for nm, v in zip(names, st.q)}
    gate.reset(prev)
    counts, lat, xy, qs = Counter(), [], [], []
    viol = track_after = 0
    fell, settle, steps = False, None, n
    for k in range(n):
        st = sim.state()
        xy.append(None if st.xy is None else np.asarray(st.xy, float).copy())
        qs.append(np.asarray(st.q, float).copy())
        if stop_at is not None and k > stop_at and settle is None and default is not None \
                and np.all(np.abs(np.asarray(st.q) - default) <= SETTLE_TOL) \
                and (still_qd is None or np.all(np.abs(np.asarray(st.qd)) <= still_qd)):
            settle = (k - stop_at) * dt
        t = k * dt
        ref = frames[k] if k < len(frames) else None
        stop = stop_at is not None and k == stop_at
        t0 = time.perf_counter()
        out = loop.tick(st, st.pelvis_z, ref, stop)
        measured = {nm: float(v) for nm, v in zip(names, st.q)}
        cmd = gate.step({nm: float(v) for nm, v in zip(names, out.q)}, t, out.mode, t, measured, True, stop,
                        out.mode == "off")
        lat.append((time.perf_counter() - t0) * 1e3)
        counts[cmd.status] += 1
        if out.mode == "off":
            fell, steps = True, k
            break
        if stop_at is not None and k > stop_at and out.mode == "track" and cmd.status in PASSED:
            track_after += 1
        for nm in names:
            lo, hi = limits[nm]
            c = cmd.q[nm]
            if c < lo - 1e-9 or c > hi + 1e-9 or abs(c - prev[nm]) > caps[nm] / rate_hz + 1e-9:
                viol += 1
                break
        prev = dict(cmd.q)
        sim.step(np.array([cmd.q[nm] for nm in names]))
    n_ref = len(frames)
    completion = 1.0 if not fell else (min(steps, n_ref) / n_ref if n_ref else 0.0)
    if fell:
        settle = None
    return SegOut(steps, n_ref, fell, completion, viol, track_after, settle, dict(counts), lat, xy, qs)


def check(th, gated, ungated, stand, stops, lat_ms, violations):
    r = {}
    drop = {c: round(ungated[c] - gated.get(c, 0.0), 4) for c in ungated}
    r["completion_drop"] = {"pass": all(gated.get(c, 0.0) >= ungated[c] - th["completion_drop_max"] - 1e-9 for c in ungated),
                            "value": drop}
    falls, drift = stand
    r["stand_20s"] = {"pass": falls <= th["stand_20s_falls_max"] and drift <= th["stand_20s_drift_max_m"],
                      "value": {"falls": falls, "drift_m": drift}}
    r["safety_violations"] = {"pass": violations <= th["safety_violations_max"], "value": violations}
    tas = int(sum(s.track_after_stop for s in stops))
    r["track_after_stop"] = {"pass": tas <= th["track_after_stop_max"], "value": tas}
    sf = int(sum(s.fell for s in stops))
    r["stop_falls"] = {"pass": sf <= th["stop_falls_max"], "value": sf}
    st = [s.settle_s for s in stops]
    r["stop_settle"] = {"pass": bool(st) and all(x is not None and x <= th["stop_settle_s_max"] for x in st),
                        "value": None if any(x is None for x in st) or not st else max(st),
                        "n_never": sum(x is None for x in st)}
    p99 = float(np.percentile(lat_ms, 99)) if len(lat_ms) else float("inf")
    r["policy_latency_p99"] = {"pass": p99 <= th["policy_latency_p99_ms_max"], "value": p99}
    r["verdict"] = "MOCK PASS" if all(v["pass"] for v in r.values() if isinstance(v, dict)) else "MOCK FAIL"
    return r
