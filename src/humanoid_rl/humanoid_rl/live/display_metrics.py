"""Version A display-check metrics (pure; used by scripts/rl_display_probe.py). Thresholds: display_check in
src/humanoid_rl/eval/live_mock_thresholds.yaml (pre-registered)."""
from __future__ import annotations

import bisect

import numpy as np


def latest_before(samples, t):
    i = bisect.bisect_right([s[0] for s in samples], t)
    return samples[i - 1][1] if i else None


def joint_errors(gz, mj, names):
    ts = [s[0] for s in mj]
    out = []
    for t, v in gz:
        i = bisect.bisect_right(ts, t)
        if i and all(n in v for n in names):
            m = mj[i - 1][1]
            out.append(max(abs(float(v[n]) - float(m[n])) for n in names))
    return out


def base_errors(gz, mj):
    ts = [s[0] for s in mj]
    out = []
    for t, p in gz:
        i = bisect.bisect_right(ts, t)
        if i:
            out.append(float(np.linalg.norm(np.asarray(p[:3], float) - np.asarray(mj[i - 1][1][:3], float))))
    return out


def neck_violations(cmds, limits, caps, rate_hz):
    n, prev = 0, None
    for _, q in cmds:
        bad = any(q[j] < limits[j][0] - 1e-9 or q[j] > limits[j][1] + 1e-9 for j in q if j in limits)
        if prev is not None:
            bad = bad or any(abs(q[j] - prev[j]) > caps[j] / rate_hz + 1e-9 for j in q if j in caps and j in prev)
        n += bool(bad)
        prev = q
    return n


def rtf(clock):
    if len(clock) < 2:
        return 0.0
    (w0, s0), (w1, s1) = clock[0], clock[-1]
    return (s1 - s0) / max(w1 - w0, 1e-9)


def _p95(x):
    return float(np.percentile(x, 95)) if len(x) else float("inf")


def judge(th, m):
    r = {"caption": {"pass": bool(m["caption_ok"]) == bool(th["caption_published"]), "value": bool(m["caption_ok"])},
         "display_joint_err_p95": {"pass": _p95(m["joint_err"]) <= th["display_joint_err_p95_rad_max"],
                                   "value": _p95(m["joint_err"]), "n": len(m["joint_err"])},
         "display_base_err_p95": {"pass": _p95(m["base_err"]) <= th["display_base_err_p95_m_max"],
                                  "value": _p95(m["base_err"]), "n": len(m["base_err"])},
         "neck_violations": {"pass": m["neck_violations"] <= th["neck_violations_max"], "value": m["neck_violations"]},
         "real_time_factor": {"pass": m["rtf"] >= th["real_time_factor_min"] - 1e-12, "value": m["rtf"]}}
    r["verdict"] = "DISPLAY PASS" if all(v["pass"] for v in r.values()) else "DISPLAY FAIL"
    return r
