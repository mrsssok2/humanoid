#!/usr/bin/env python3
"""Write the stock-G1 constants the live policy node needs (version A) from the TRAINING env itself, so they cannot
drift from training: joint order, default pose (Playground keyframe), the env's clip limits (legs: _leg_lo/_leg_hi,
upper: _up_lo/_up_hi = MuJoCo range tightened by URDF + safety.yaml) and the gait frequency (middle of Playground's
reset range). Builds the JAX env (no stepping): run on CPU under the GPU lock, nice 19.
    CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu nice -n 19 .venv-train/bin/python scripts/gen_live_defaults.py OUT.json"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_rl", "humanoid_common", "humanoid_safety", "humanoid_teleop")]


def main():
    from humanoid_rl.runtime.obs_layout import STOCK_G1_JOINTS
    from humanoid_rl.stage2.reference import MotionBank
    from humanoid_rl.train.g1_track_env import G1TrackEnv, default_config
    z = lambda *s: np.zeros(s, np.float32)  # noqa: E731
    bank = MotionBank(joints=z(1, 2, 29), root_vel=z(1, 2, 3), height=z(1, 2), yaw_rate=z(1, 2), keypoints=z(1, 2, 8, 3),
                      length=np.full(1, 2, np.int32), level=np.ones(1, np.int32), category=np.zeros(1, np.int32),
                      ids=np.array(["x#0"]), dt=0.02, split="train")
    env = G1TrackEnv(bank=bank, config=default_config("v4a"), eval_mode=True)
    if list(env._joint_names) != list(STOCK_G1_JOINTS):
        raise SystemExit(f"env joint order {env._joint_names} != STOCK_G1_JOINTS")
    lo = np.concatenate([np.asarray(env._leg_lo), np.asarray(env._up_lo)])
    hi = np.concatenate([np.asarray(env._leg_hi), np.asarray(env._up_hi)])
    out = {"joints": list(STOCK_G1_JOINTS), "default_pose": np.asarray(env._default_pose).tolist(),
           "lo": lo.tolist(), "hi": hi.tolist(), "action_scale": float(env._config.action_scale),
           "gait_freq": 1.375, "base_variant": "v4a"}
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
    print("wrote", sys.argv[1])


if __name__ == "__main__":
    main()
