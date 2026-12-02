#!/usr/bin/env python3
"""Version A DIAGNOSTICS (not a judged run; no thresholds here). In-process loop as scripts/mock_live_session.py
(LivePolicyLoop -> RLGate -> MujocoSim, same DEV segment order), with two probes:
  delay  : the gate's command reaches the sim D control ticks late (D = 0..3; the sim holds the last applied command
           meanwhile), as a ROS hop sim -> policy -> safety node -> sim could do. Per D: falls / completion per category
           (gated) and stand 20 s.
  stop   : stop at tick 100, then 10 s of "stand"; per joint |q - default| and |qd| at 1 / 3 / 10 s after the stop, and the
           gate's commanded target vs default (does the robot hold still away from the pose, or keep moving?).
CPU only, nice 19:
  CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu nice -n 19 .venv-train/bin/python scripts/rl_loop_diag.py OUT.json \
      --policy P.json --defaults src/humanoid_rl/config/live_defaults_v4a.json --model rl_runs/live/g1_v4a.mjb \
      --bank rl_runs/stage2_banks_v4a/stage2_v4a/banks/dev.npz [--delays 0 1 2 3] [--segments 40]"""
import argparse
import json
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_rl", "humanoid_common", "humanoid_safety", "humanoid_teleop")]


class DelayedSim:
    """Wraps MujocoSim: step(u) applies the command queued `delay` ticks ago (holds the last applied one until then).
    Records each applied command and the state after the step."""

    def __init__(self, sim, delay):
        self.sim, self.delay = sim, delay
        self.log = []

    def reset(self):
        self.sim.reset()
        self.q = deque()
        self.applied = self.sim.data.ctrl.copy()
        self.log = []

    def state(self):
        return self.sim.state()

    def step(self, u):
        self.q.append(np.asarray(u, float).copy())
        if len(self.q) > self.delay:
            self.applied = self.q.popleft()
        self.sim.step(self.applied)
        s = self.sim.state()
        self.log.append((self.applied.copy(), np.asarray(s.q, float).copy(), np.asarray(s.qd, float).copy()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--policy", required=True)
    ap.add_argument("--defaults", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--delays", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--segments", type=int, default=40)
    ap.add_argument("--stop-segments", type=int, default=10)
    a = ap.parse_args()
    from humanoid_common.kinematics import URDFModel
    from humanoid_common.paths import G1PL_URDF
    from humanoid_rl.live.mock_session import run_segment
    from humanoid_rl.runtime.live_obs import LiveObsBuilder, RefFrame
    from humanoid_rl.runtime.mujoco_sim import MujocoSim
    from humanoid_rl.runtime.obs_layout import STOCK_G1_JOINTS
    from humanoid_rl.runtime.stage2_policy import LivePolicyLoop, Stage2Policy
    from humanoid_rl.stage2.reference import CATEGORIES, MotionBank, ramp_s_for
    from humanoid_safety.config import load_safety_config
    from humanoid_safety.rl_gate import RLGate, rl_limits

    names = list(STOCK_G1_JOINTS)
    d = json.loads(Path(a.defaults).read_text())
    default, lo, hi = (np.asarray(d[k], float) for k in ("default_pose", "lo", "hi"))
    lim, caps = rl_limits(load_safety_config(), URDFModel(G1PL_URDF), names)
    cap_arr = np.array([caps[n] for n in names])
    policy = Stage2Policy.from_json(a.policy, default, lo, hi)
    base = MujocoSim.from_mjb(a.model, ctrl_dt=0.02)
    bank = MotionBank.load(a.bank)
    dt = float(bank.dt)
    by = defaultdict(list)
    for k in range(len(bank.ids)):
        by[int(bank.category[k])].append(k)
    order, i = [], 0
    while len(order) < min(a.segments, len(bank.ids)):
        for c in sorted(by):
            if i < len(by[c]) and len(order) < a.segments:
                order.append(by[c][i])
        i += 1

    def frames(k):
        return [RefFrame(q=np.asarray(bank.joints[k, t], float), root_vel=np.asarray(bank.root_vel[k, t], float),
                         height=float(bank.height[k, t]), yaw_rate=float(bank.yaw_rate[k, t])) for t in range(int(bank.length[k]))]

    def go(sim, fr, ramp_s, **kw):
        sim.reset()
        loop = LivePolicyLoop(policy, LiveObsBuilder(default, dt=dt, ramp_s=ramp_s, gait_freq=d["gait_freq"]))
        return run_segment(sim, loop, RLGate(lim, caps, 1.0 / dt, 0.3), names, fr, lim, caps, rate_hz=1.0 / dt, **kw)

    res = {"diagnostic": "not a judged run", "policy": a.policy, "delay": {}, "stop": []}
    for D in a.delays:
        sim = DelayedSim(base, D)
        comp, falls, fell_ids = defaultdict(list), 0, []
        for k in order:
            fr = frames(k)
            o = go(sim, fr, ramp_s_for(fr[0].q, default, cap_arr))
            comp[CATEGORIES[int(bank.category[k])]].append(o.completion)
            falls += o.fell
            if o.fell:
                fell_ids.append(f"{bank.ids[k]}@{o.steps}")
        o = go(sim, [], 0.5, n_steps=int(round(20.0 / dt)))
        xy = [p for p in o.xy if p is not None]
        res["delay"][D] = {"falls": falls, "of": len(order), "fell": fell_ids,
                           "completion": {c: float(np.mean(v)) for c, v in comp.items()},
                           "stand_20s": {"fell": bool(o.fell), "steps": o.steps,
                                         "drift_m": float(np.linalg.norm(xy[-1] - xy[0])) if xy else None}}
        print(f"delay {D}: falls {falls}/{len(order)} stand fell {o.fell} {fell_ids}", flush=True)

    sim = DelayedSim(base, 0)
    marks = {"1s": 50, "3s": 150, "10s": 500}
    for k in order[:a.stop_segments]:
        fr = frames(k)
        o = go(sim, fr, ramp_s_for(fr[0].q, default, cap_arr), n_steps=100 + 500, stop_at=100, default=default)
        row = {"id": str(bank.ids[k]), "fell": o.fell, "settle_s": o.settle_s}
        for m, j in marks.items():
            if 100 + j - 1 < len(sim.log):
                u, q, qd = sim.log[100 + j - 1]
                dq = np.abs(q - default)
                w = slice(100 + j - 25, 100 + j)                     # last 0.5 s before the mark
                spd = np.max(np.abs([x[2] for x in sim.log[w]]), axis=0)
                row[m] = {"max_dev_rad": float(dq.max()), "worst": names[int(dq.argmax())],
                          "n_over_0.05": int((dq > 0.05).sum()),
                          "over_0.05": {names[i]: round(float(dq[i]), 3) for i in np.flatnonzero(dq > 0.05)},
                          "max_speed_rad_s_last_0.5s": float(spd.max()), "speed_worst": names[int(spd.argmax())],
                          "cmd_vs_default_max_rad": float(np.abs(u - default).max()),
                          "cmd_worst": names[int(np.abs(u - default).argmax())]}
        res["stop"].append(row)
        print(f"stop {row['id']}: " + " ".join(f"{m} dev {row[m]['max_dev_rad']:.3f} ({row[m]['worst']}) speed "
                                                 f"{row[m]['max_speed_rad_s_last_0.5s']:.3f}" for m in marks if m in row), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
