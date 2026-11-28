#!/usr/bin/env python3
"""INC-0035 analysis (a): joint speeds REQUIRED by the teach probe's synthetic demo vs the leg speed caps (safety.yaml).
Rebuilds scripts/teach_probe.demo() leg joint angles (same generator: synthetic_legs.legs_for, 30 fps), host only.
Reports per leg joint: peak speed raw (30 fps finite differences), after the teach save smoothing (0.1 s zero-phase
moving average = process_recording), the cap, and the slow-down factor the save needs."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(ROOT / p) for p in ("src/humanoid_common", "src/humanoid_teleop", "src/humanoid_teleop/test",
                                         "src/humanoid_brain", "src/humanoid_safety")]
from synthetic_legs import leg_points, legs_for  # noqa: E402
from humanoid_brain.motion.teach import _smooth  # noqa: E402

FL = yaml.safe_load((ROOT / "src/humanoid_common/config/foot_lock.yaml").read_text())
CAPS = yaml.safe_load((ROOT / "src/humanoid_safety/config/safety.yaml").read_text())["legs"]["velocity_caps_rad_s"]
Z0 = FL["stand_z"]
A0 = {s: leg_points({}, s)["ankle"] for s in ("left", "right")}
FEET0 = {s: np.array([A0[s][0], A0[s][1], Z0 + A0["left"][2]]) for s in A0}


def demo_q(knee=1.2, swing_frames=15):
    """Same sequence as teach_probe.demo(): 1 s still, knee lift 0.8 s, 0.2 m step left, 1 s still (legs only)."""
    q0, _ = legs_for((0, 0, Z0), 0.0, FEET0)
    fr = [q0] * 30
    for k in range(24):
        s = math.sin(math.pi * (k + 1) / 25)
        q = dict(q0)
        q.update(left_hip_pitch_joint=-0.9 * s * knee / 1.2, left_knee_joint=knee * s, left_ankle_pitch_joint=-0.3 * s)
        fr.append(q)
    f = {s: FEET0[s].copy() for s in FEET0}
    p = np.array([0.0, 0.0, Z0 - 0.08])
    for side in ("left", "right"):
        start = f[side].copy()
        for k in range(1, swing_frames + 1):
            a = k / swing_frames
            h = min(1.0, max(0.0, (a - 0.25) / 0.5))
            h = h * h * (3 - 2 * h)
            f[side] = start + np.array([0.0, 0.2 * h, 0.06 * math.sin(math.pi * a)])
            fr.append(legs_for(p, 0.0, f)[0])
        if side == "left":
            p0 = p.copy()
            for k in range(1, swing_frames + 1):
                p = p0 + np.array([0.0, 0.2, 0.0]) * k / swing_frames
                fr.append(legs_for(p, 0.0, f)[0])
    return fr + [fr[-1]] * 30


def report(swing_frames):
    fr = demo_q(swing_frames=swing_frames)
    names = list(fr[0])
    Q = np.array([[f[n] for n in names] for f in fr])
    dt = 1 / 30
    raw = np.abs(np.diff(Q, axis=0)) / dt
    sm = np.abs(np.diff(_smooth(Q, 3), axis=0)) / dt            # 0.1 s at 30 fps = 3 samples (process_recording)
    rows = []
    for j, n in enumerate(names):
        cap = next(v for g, v in CAPS.items() if g in n)
        rows.append({"joint": n, "peak_raw_rad_s": round(float(raw[:, j].max()), 2),
                     "peak_smoothed_rad_s": round(float(sm[:, j].max()), 2), "cap_rad_s": cap,
                     "ratio_smoothed": round(float(sm[:, j].max() / cap), 2),
                     "at_t_s": round(float((np.argmax(sm[:, j]) + 0.5) * dt), 2)})
    rows.sort(key=lambda r: -r["ratio_smoothed"])
    need = max(r["ratio_smoothed"] for r in rows)
    steps = 0
    while 1.15 ** steps < need:
        steps += 1
    return {"swing_s_per_foot": swing_frames / 30, "worst": rows[:5], "slowdown_needed": round(need, 2),
            "save_slowdown_steps_x1.15": steps, "saved_speed_percent": round(100 / 1.15 ** steps)}


out = {"caps": CAPS, "probe_demo_0.5s_per_foot": report(15), "slower_demo_1.0s_per_foot": report(30)}
print(json.dumps(out, indent=1))
(Path(__file__).parent / "a_step_speeds.json").write_text(json.dumps(out, indent=1))


def jump_vs_swing():
    """Split the peaks: the one-frame transition knee-lift -> step (pelvis Z0 -> Z0 - 0.08 m) vs the step itself."""
    fr = demo_q()
    names = list(fr[0])
    Q = np.array([[f[n] for n in names] for f in fr])
    sm = np.abs(np.diff(_smooth(Q, 3), axis=0)) * 30
    jump = list(range(51, 58))                                   # frames around index 54 (end of the knee lift)
    rest = [i for i in range(len(sm)) if i not in jump]
    caps = np.array([next(v for g, v in CAPS.items() if g in n) for n in names])
    d = np.abs(Q[54] - Q[53])
    return {"transition_frame": 54, "pelvis_drop_m_in_one_frame": 0.08,
            "largest_one_frame_jumps_rad": {names[j]: round(float(d[j]), 3) for j in np.argsort(-d)[:4]},
            "max_ratio_in_transition": round(float((sm[jump] / caps).max()), 2),
            "max_ratio_outside_transition": round(float((sm[rest] / caps).max()), 2),
            "worst_outside": names[int(np.argmax((sm[rest] / caps).max(axis=0)))]}


j = jump_vs_swing()
print(json.dumps(j, indent=1))
out["jump_vs_swing"] = j
(Path(__file__).parent / "a_step_speeds.json").write_text(json.dumps(out, indent=1))
