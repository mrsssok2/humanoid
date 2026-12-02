#!/usr/bin/env python3
"""Export the TRAINING env's MuJoCo model (G1TrackEnv v4a, after its edits: wrist kp 20, INC-0047) as an MJB for the
version-A MuJoCo sim node, plus a JSON sidecar. Derived from Playground / Menagerie G1 (Unitree BSD-3): written under
rl_runs/ (git-ignored), never committed. Builds the JAX env (no stepping): CPU, under the GPU lock, nice 19.
    CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu nice -n 19 .venv-train/bin/python scripts/gen_live_sim_model.py OUT.mjb"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_rl", "humanoid_common", "humanoid_safety", "humanoid_teleop")]


def main():
    import mujoco
    from humanoid_rl.runtime.mujoco_sim import MujocoSim, actuator_kp
    from humanoid_rl.runtime.obs_layout import STOCK_G1_JOINTS
    from humanoid_rl.stage2.reference import MotionBank
    from humanoid_rl.train.g1_track_env import G1TrackEnv, default_config
    z = lambda *s: np.zeros(s, np.float32)  # noqa: E731
    bank = MotionBank(joints=z(1, 2, 29), root_vel=z(1, 2, 3), height=z(1, 2), yaw_rate=z(1, 2), keypoints=z(1, 2, 8, 3),
                      length=np.full(1, 2, np.int32), level=np.ones(1, np.int32), category=np.zeros(1, np.int32),
                      ids=np.array(["x#0"]), dt=0.02, split="train")
    cfg = default_config("v4a")
    env = G1TrackEnv(bank=bank, config=cfg, eval_mode=True)
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    mujoco.mj_saveModel(env.mj_model, str(out), None)
    sim = MujocoSim.from_mjb(out, ctrl_dt=cfg.ctrl_dt)               # the same checks the node runs
    names = [sim.model.joint(sim.model.actuator_trnid[i, 0]).name for i in range(sim.model.nu)]
    if names != list(STOCK_G1_JOINTS):
        raise SystemExit("actuator order differs from STOCK_G1_JOINTS")
    meta = {"base_variant": "v4a", "ctrl_dt": cfg.ctrl_dt, "timestep": float(sim.model.opt.timestep),
            "n_substeps": sim.n_substeps, "training_impl": str(cfg.impl),
            "wrist_kp": {j: actuator_kp(sim.model, j) for j in names if "wrist" in j},
            "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print("wrote", out, meta["sha256"][:12], "n_substeps", sim.n_substeps)


if __name__ == "__main__":
    main()
