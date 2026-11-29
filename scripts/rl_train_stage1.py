#!/usr/bin/env python3
"""RL phase 2, STAGE 1 training (GPU; Colab / RunPod, never on the shared 6 GB laptop GPU): velocity tracking with
gravity on, MuJoCo Playground 0.2.0 (MJX) G1 joystick env + Brax PPO. RESUMABLE: re-run the same command and it
continues from the newest checkpoint in --ckpt-dir (Brax/orbax checkpoints, one per eval, one session dir per
(re)start).

    python scripts/rl_train_stage1.py --ckpt-dir /content/drive/MyDrive/humanoid_rl/stage1 --smoke   # ~15 min check
    python scripts/rl_train_stage1.py --ckpt-dir /workspace/ckpt/stage1                              # full run

--env G1JoystickFlatTerrain = Playground's STOCK G1 (29 DoF, menagerie model): proves the pipeline (install, GPU,
checkpoint, resume, export). G1+ (31 DoF, our MJCF) needs the Playground-compatible variant described in
docs/rl_phase2_plan.md (named foot/shin geoms, sensors, 'knees_bent' key); it is NOT built yet and --env G1Plus... fails.
NOT RUN by me: no GPU training has been run for this project yet.
"""
import argparse
import functools
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _steps(d: Path):
    return sorted(int(p.name) for p in d.glob("*") if p.is_dir() and re.fullmatch(r"\d+", p.name))


def sessions(ckpt_dir: Path):
    """Each (re)start writes to its own session dir s000, s001, ... because Brax restarts its step count at 0 after a
    restore. Returns [(session_dir, last_step)] for sessions that saved at least one checkpoint."""
    out = []
    for d in sorted(ckpt_dir.glob("s[0-9][0-9][0-9]")):
        st = _steps(d)
        if st:
            out.append((d, st[-1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--env", default="G1JoystickFlatTerrain")
    ap.add_argument("--timesteps", type=int, default=None, help="total (default: Playground's tuned value, 200M)")
    ap.add_argument("--num-envs", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="~15 min: 2048 envs, 5M steps, 4 evals (to MEASURE steps/s)")
    ap.add_argument("--full-envelope", action="store_true",
                    help="Playground's command ranges (|vx|<=1, |vy|<=0.5, |wz|<=1) instead of ours (0.5 / 0.3 / 0.8)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.env.startswith("G1Plus"):
        sys.exit("G1+ Playground env not built yet (see docs/rl_phase2_plan.md, stage 1b)")

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.agents.ppo import train as ppo
    from mujoco_playground import registry, wrapper
    from mujoco_playground.config import locomotion_params

    ckpt = Path(a.ckpt_dir)
    ckpt.mkdir(parents=True, exist_ok=True)
    cfg = locomotion_params.brax_ppo_config(a.env)
    if a.smoke:
        cfg.num_timesteps, cfg.num_envs, cfg.num_evals = 5_000_000, 2048, 4   # >= 3 intervals: one is JIT compile
    if a.timesteps:
        cfg.num_timesteps = a.timesteps
    if a.num_envs:
        cfg.num_envs = a.num_envs
    prev = sessions(ckpt)
    done = sum(st for _, st in prev)
    session = ckpt / f"s{len(list(ckpt.glob('s[0-9][0-9][0-9]'))):03d}"
    remaining = cfg.num_timesteps - done
    meta = {"env": a.env, "total": cfg.num_timesteps, "num_envs": cfg.num_envs, "smoke": a.smoke,
            "envelope": "playground" if a.full_envelope else "ours", "done_before": done, "devices": [str(d) for d in jax.devices()],
            "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    print(json.dumps(meta))
    if remaining <= 0:
        print("already complete")
    else:
        # MINIMAL stage 1: stand (10 % zero commands, stand_still reward) + walk inside OUR envelope (= the eval's)
        over = {} if a.full_envelope else {"lin_vel_x": [-0.5, 0.5], "lin_vel_y": [-0.3, 0.3], "ang_vel_yaw": [-0.8, 0.8]}
        env = registry.load(a.env, config_overrides=over)
        eval_env = registry.load(a.env, config_overrides=over)
        net = functools.partial(ppo_networks.make_ppo_networks, **cfg.network_factory)
        log = (ckpt / "progress.jsonl").open("a")
        t0 = time.time()

        def progress(step, metrics):
            row = {"step": int(step) + done, "wall_s": round(time.time() - t0, 1),
                   **{k: float(v) for k, v in metrics.items() if k.startswith("eval/episode_reward") or k == "eval/walltime"}}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(row)

        params = {k: v for k, v in cfg.to_dict().items() if k != "network_factory"}
        params.update(num_timesteps=remaining, num_evals=max(1, round(cfg.num_evals * remaining / cfg.num_timesteps)))
        restore = f"{prev[-1][0]}/{prev[-1][1]:012d}" if prev else None
        make_policy, trained, metrics = ppo.train(
            environment=env, eval_env=eval_env, network_factory=net, seed=a.seed + done, progress_fn=progress,
            wrap_env_fn=wrapper.wrap_for_brax_training, randomization_fn=registry.get_domain_randomizer(a.env),
            save_checkpoint_path=str(session), restore_checkpoint_path=restore, **params)
        export(trained, env.action_size, ckpt, cfg)
        (ckpt / "DONE").write_text(json.dumps({**meta, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}))


def export(params, n_act, ckpt: Path, cfg):
    sys.path[:0] = [str(ROOT / "src/humanoid_rl"), str(ROOT / "src/humanoid_common")]
    import numpy as np

    from humanoid_rl.export import actor_from_brax, to_json, to_onnx
    norm, policy = params[0], params[1]
    W, B = actor_from_brax(policy, n_act)
    mean, std = np.asarray(norm.mean["state"] if isinstance(norm.mean, dict) else norm.mean), \
        np.asarray(norm.std["state"] if isinstance(norm.std, dict) else norm.std)
    out = ckpt / "export"
    out.mkdir(exist_ok=True)
    to_json(out / "policy.json", W, B, "swish", mean, std, {"env": cfg.get("env_name", "")})
    try:
        to_onnx(str(out / "policy.onnx"), W, B, "swish", mean, std)
    except ImportError:
        print("onnx not installed: JSON export only")
    print("exported to", out)


if __name__ == "__main__":
    main()
