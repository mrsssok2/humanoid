#!/usr/bin/env python3
"""Record a MuJoCo state stream for the Gazebo DISPLAY-ONLY diagnostic (no policy in the Gazebo run). In-process loop as
the mock session (LivePolicyLoop -> RLGate -> MujocoSim): 10 s stand, DEV segments tracked back to back for 30 s, stop,
20 s stand. Saves t, q (29, STOCK_G1_JOINTS order), qd, pelvis pos (3) and quat (w x y z) at 50 Hz to OUT.npz
(derived from DEV mocap: keep it under rl_runs/, git-ignored). CPU, ~10 s.
  CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu nice -n 19 .venv-train/bin/python scripts/rl_record_stream.py OUT.npz \
      --policy P.json --defaults src/humanoid_rl/config/live_defaults_v4a.json --model rl_runs/live/g1_v4a.mjb \
      --bank rl_runs/stage2_banks_v4a/stage2_v4a/banks/dev.npz"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_rl", "humanoid_common", "humanoid_safety", "humanoid_teleop")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--policy", required=True)
    ap.add_argument("--defaults", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--bank", required=True)
    a = ap.parse_args()
    from humanoid_common.kinematics import URDFModel
    from humanoid_common.paths import G1PL_URDF
    from humanoid_rl.runtime.live_obs import LiveObsBuilder, RefFrame
    from humanoid_rl.runtime.mujoco_sim import MujocoSim
    from humanoid_rl.runtime.obs_layout import STOCK_G1_JOINTS
    from humanoid_rl.runtime.stage2_policy import LivePolicyLoop, Stage2Policy
    from humanoid_rl.stage2.reference import MotionBank
    from humanoid_safety.config import load_safety_config
    from humanoid_safety.rl_gate import RLGate, rl_limits

    names = list(STOCK_G1_JOINTS)
    d = json.loads(Path(a.defaults).read_text())
    default, lo, hi = (np.asarray(d[k], float) for k in ("default_pose", "lo", "hi"))
    lim, caps = rl_limits(load_safety_config(), URDFModel(G1PL_URDF), names)
    sim = MujocoSim.from_mjb(a.model, ctrl_dt=0.02)
    sim.reset()
    bank = MotionBank.load(a.bank)
    loop = LivePolicyLoop(Stage2Policy.from_json(a.policy, default, lo, hi),
                          LiveObsBuilder(default, dt=0.02, ramp_s=0.5, gait_freq=d["gait_freq"]))
    gate = RLGate(lim, caps, 50.0, 0.3)
    gate.reset({n: float(v) for n, v in zip(names, sim.state().q)})
    ref = []
    walk = [k for k in range(len(bank.ids)) if str(bank.ids[k]).split("#")[0] in ("02_01", "05_02", "36_02")]
    for k in walk:
        ref += [RefFrame(q=np.asarray(bank.joints[k, t], float), root_vel=np.asarray(bank.root_vel[k, t], float),
                         height=float(bank.height[k, t]), yaw_rate=float(bank.yaw_rate[k, t])) for t in range(int(bank.length[k]))]
    ref = ref[:1500]
    plan = [None] * 500 + ref + ["stop"] + [None] * 1000
    rec = {k: [] for k in ("t", "q", "qd", "pos", "quat")}
    for i, r in enumerate(plan):
        st = sim.state()
        stop = r == "stop"
        out = loop.tick(st, st.pelvis_z, None if (r is None or stop) else r, stop)
        cmd = gate.step({n: float(v) for n, v in zip(names, out.q)}, i * 0.02, out.mode, i * 0.02,
                        {n: float(v) for n, v in zip(names, st.q)}, True, stop, out.mode == "off")
        sim.step(np.array([cmd.q[n] for n in names]))
        s = sim.state()
        rec["t"].append(i * 0.02)
        rec["q"].append(np.asarray(s.q, float))
        rec["qd"].append(np.asarray(s.qd, float))
        rec["pos"].append(np.array(sim.data.qpos[:3], float))
        rec["quat"].append(np.array(sim.data.qpos[3:7], float))
        if out.mode == "off":
            print(f"fell at tick {i}")
            break
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, names=np.array(names), **{k: np.asarray(v) for k, v in rec.items()})
    print(f"{len(rec['t'])} frames, pelvis z {np.min(np.asarray(rec['pos'])[:, 2]):.3f}..{np.max(np.asarray(rec['pos'])[:, 2]):.3f}")


if __name__ == "__main__":
    main()
