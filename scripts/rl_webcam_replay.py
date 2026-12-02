#!/usr/bin/env python3
"""CPU replay of a webcam dry run's operator LEAN through the live loop in one process (INC-0071 diagnostic; not judged).
Same loop as scripts/mock_live_session.py: reference -> LivePolicyLoop (p021M) -> RLGate (safety.yaml) -> MujocoSim.
WHAT CAN BE REPLAYED: record.jsonl keeps the operator's waist angles (op_waist = chest vs pelvis, the definition the
full-body emulator uses for the waist target) but NOT the teleop arm / leg targets or the base pose request (no
landmarks are recorded). So the reference here = the stand pose (default) for every joint except the waist (yaw, roll,
pitch) = op_waist, sample-and-hold at the camera rate, clipped to the training limits; root velocity 0, height 0, yaw
rate 0 (WALK_XY was off in run 2). It tests the LEAN part of INC-0071, not the legs / arms the operator also moved.
Conditions (fixed BEFORE any run, 2026-12-02):
  stand     control: stand reference only (no operator)
  recorded  waist from op_waist as recorded
  capped    as recorded, waist pitch capped at the 99th percentile of waist pitch in the stage-2 TRAIN bank
  rate_off  as recorded, gate speed caps off (limits still on) - diagnostic only, never a live setting
Window: from the safety node's "mode -> camera" time for --seconds (default 10 s); deterministic (one run each).
  CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu nice -n 19 .venv-train/bin/python scripts/rl_webcam_replay.py OUT.json \
      --run rl_runs/live/webcam/20261202T095755Z --t0 1796205497.268 --policy P.json \
      --defaults src/humanoid_rl/config/live_defaults_v4a.json --model rl_runs/live/g1_v4a.mjb \
      --bank rl_runs/stage2_banks_v4a/stage2_v4a/banks/train.npz"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_rl", "humanoid_common", "humanoid_safety", "humanoid_teleop")]
WAIST = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--run", required=True)
    ap.add_argument("--t0", type=float, required=True)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--defaults", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--bank", required=True)
    a = ap.parse_args()
    from humanoid_common.kinematics import URDFModel
    from humanoid_common.paths import G1PL_URDF
    from humanoid_rl.live.mock_session import run_segment
    from humanoid_rl.runtime.live_obs import LiveObsBuilder, RefFrame
    from humanoid_rl.runtime.mujoco_sim import MujocoSim
    from humanoid_rl.runtime.obs_layout import STOCK_G1_JOINTS
    from humanoid_rl.runtime.stage2_policy import LivePolicyLoop, Stage2Policy
    from humanoid_rl.stage2.reference import MotionBank, ramp_s_for
    from humanoid_safety.config import load_safety_config
    from humanoid_safety.rl_gate import RLGate, rl_limits

    names = list(STOCK_G1_JOINTS)
    wi = [names.index(n) for n in WAIST]
    d = json.loads(Path(a.defaults).read_text())
    default, lo, hi = (np.asarray(d[k], float) for k in ("default_pose", "lo", "hi"))
    lim, caps = rl_limits(load_safety_config(), URDFModel(G1PL_URDF), names)
    cap_arr = np.array([caps[n] for n in names])
    policy = Stage2Policy.from_json(a.policy, default, lo, hi)
    sim = MujocoSim.from_mjb(a.model, ctrl_dt=0.02)
    bank = MotionBank.load(a.bank)
    dt = 1.0 / 50
    wp = np.concatenate([bank.joints[k, :int(bank.length[k]), wi[2]] for k in range(len(bank.ids))])
    pitch_cap = float(np.percentile(wp, 99))

    rows = [json.loads(line) for line in open(f"{a.run}/record.jsonl")]
    rows = [r for r in rows if "op_waist" in r and a.t0 <= r["t"] <= a.t0 + a.seconds]
    n = int(round(a.seconds / dt))
    wa, j = np.zeros((n, 3)), 0
    for k in range(n):                                     # sample-and-hold at the camera rate
        while j + 1 < len(rows) and rows[j + 1]["t"] - a.t0 <= k * dt:
            j += 1
        wa[k] = rows[j]["op_waist"] if rows and rows[j]["t"] - a.t0 <= k * dt else 0.0

    def frames(waist, pitch_max=None):
        out = []
        for k in range(n):
            q = default.copy()
            if waist is not None:
                q[wi] = waist[k]
                if pitch_max is not None:
                    q[wi[2]] = min(q[wi[2]], pitch_max)
            q = np.clip(q, lo, hi)
            out.append(RefFrame(q=q, root_vel=np.zeros(3), height=0.0, yaw_rate=0.0))
        return out

    conds = {"stand": (frames(None), True), "recorded": (frames(wa), True), "capped": (frames(wa, pitch_cap), True),
             "rate_off": (frames(wa), False)}
    res = {"diagnostic": "INC-0071 lean replay (waist only; see docstring)", "pitch_cap_rad": pitch_cap,
           "recorded_waist_pitch_max": float(wa[:, 2].max()), "n_camera_rows": len(rows), "conditions": {}}
    inf = {nm: np.inf for nm in names}
    for c, (fr, rate_on) in conds.items():
        sim.reset()
        loop = LivePolicyLoop(policy, LiveObsBuilder(default, dt=dt, ramp_s=ramp_s_for(fr[0].q, default, cap_arr),
                                                     gait_freq=d["gait_freq"]))
        gate = RLGate(lim, caps if rate_on else inf, 50.0, 0.3)
        o = run_segment(sim, loop, gate, names, fr, lim, caps if rate_on else inf, rate_hz=50.0)
        xy = np.array([p for p in o.xy if p is not None])
        vx = np.diff(xy[:, 0]) / dt if len(xy) > 1 else np.zeros(1)
        res["conditions"][c] = {"fell": o.fell, "time_to_fall_s": o.steps * dt if o.fell else None,
                                "gate": o.gate_counts, "max_forward_speed_m_s": float(np.max(vx)),
                                "x_travel_m": float(xy[-1, 0] - xy[0, 0]) if len(xy) else None}
        print(c, json.dumps(res["conditions"][c]), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print(f"pitch cap {pitch_cap:.3f} rad (train p99); recorded max {wa[:, 2].max():.3f}")


if __name__ == "__main__":
    main()
