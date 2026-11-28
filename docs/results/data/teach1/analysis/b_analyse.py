#!/usr/bin/env python3
"""INC-0035 analysis (b): in the first teach recording ('kick'), when does each stage stop moving at the end of the
demo, and how far does each lag the operator-side raw legs? Stillness: legs 0.05 rad/s, base 0.02 m/s (the save's own
thresholds). Lag: best shift (0..0.6 s) of the right knee vs raw."""
import json
import re
import sys
from pathlib import Path

import numpy as np

A = Path(__file__).parent
rows = [json.loads(l) for l in open(A / "b_record.jsonl")]
log = (A / "b_launch.log").read_text()
t_rec = float(re.search(r"\[(\d+\.\d+)\] \[brain_node\]: text received: 'record a move called kick'", log).group(1))
t_done = float(re.search(r"\[(\d+\.\d+)\] \[brain_node\]: text received: 'done'", log).group(1))
J = "right_knee_joint"


def series(kind, key=None):
    s = [(r["t"], r["q"][J] if key is None else r[key]) for r in rows if r["k"] == kind and t_rec <= r["t"] <= t_done
         and (key is not None or J in r["q"])]
    return np.array(s)


def last_moving(s, thr):
    v = np.abs(np.diff(s[:, 1]) / np.maximum(np.diff(s[:, 0]), 1e-3))
    i = np.where(v > thr)[0]
    return float(s[i[-1] + 1, 0]) if len(i) else None


def lag(ref, s):
    t = np.linspace(max(ref[0, 0], s[0, 0]) + 0.7, min(ref[-1, 0], s[-1, 0]) - 0.1, 800)
    r = np.interp(t, ref[:, 0], ref[:, 1])
    best = min(((np.mean((np.interp(t - d, s[:, 0], s[:, 1]) - r) ** 2), d) for d in np.arange(-0.6, 0.0001, 0.005)))
    return round(-float(best[1]), 3)


raw, tgt, cmd, meas = series("raw"), series("target"), series("cmd"), series("meas")
base = series("base", "y")
end = {k: last_moving(s, thr) for k, s, thr in (("raw", raw, 0.05), ("target", tgt, 0.05), ("cmd", cmd, 0.05),
                                                  ("meas", meas, 0.05), ("base_y", base, 0.02))}
t0 = end["raw"]
out = {"window_s": round(t_done - t_rec, 2), "samples": {k: len(s) for k, s in (("raw", raw), ("target", tgt), ("cmd", cmd), ("meas", meas), ("base", base))},
       "last_moving_after_raw_s": {k: (None if v is None else round(v - t0, 3)) for k, v in end.items()},
       "right_knee_lag_vs_raw_s": {"target": lag(raw, tgt), "cmd": lag(raw, cmd), "meas": lag(raw, meas)},
       "base_y_end_vs_meas_end_s": None if end["base_y"] is None or end["meas"] is None else round(end["base_y"] - end["meas"], 3)}
# base_y speed in the 0.6 s after the measured legs stopped
bt = base[(base[:, 0] > end["meas"]) & (base[:, 0] < end["meas"] + 0.6)] if end["meas"] else base[:0]
out["base_y_speed_after_meas_stop_m_s"] = None if len(bt) < 3 else round(float(np.abs(np.diff(bt[:, 1]) / np.diff(bt[:, 0])).max()), 4)
print(json.dumps(out, indent=1))
(A / "b_analysis.json").write_text(json.dumps(out, indent=1))
