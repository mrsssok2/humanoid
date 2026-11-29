#!/usr/bin/env python3
"""RL phase 2, STAGE 2 training: full-body imitation of the CMU motion bank (G1TrackEnv), warm-started from the
stage-1 policy by network surgery, per-env curriculum. Colab free (debug, smoke) / RunPod A100 (speed test, ONE full
run - only with the user's OK, via scripts/runpod_train.sh). RESUMABLE like stage 1 (session dirs s000, s001, ...).

    python scripts/rl_train_stage2.py --ckpt-dir DIR --bank TRAIN.npz --warm-start STAGE1_CKPT_DIR [--smoke | --cpu-tiny]
           [--timesteps N] [--num-envs 2048]

Warm start: newest checkpoint of the stage-1 run -> policy_surgery / value_surgery / extend_normalizer
(humanoid_rl/stage2/warmstart.py): at step 0 the legs act exactly like stage 1 and the upper body is the kinematic copy.
On a resume (own checkpoints exist) the warm start is NOT re-applied. Export: 29 outputs (legs 12 + upper residual 17).
"""
import argparse
import functools
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_s1 = importlib.util.spec_from_file_location("rl_train_stage1", ROOT / "scripts/rl_train_stage1.py")
s1 = importlib.util.module_from_spec(_s1)
_s1.loader.exec_module(s1)                       # reuse (unchanged) stage-1 helpers: sessions, jax_compat, export


def newest_checkpoint(run_dir):
    c = s1.newest_checkpoint(run_dir)                  # absolute (INC-0051)
    if not c:
        raise SystemExit(f"no stage-1 checkpoint under {run_dir}")
    return c


def warm_start_params(stage1_ckpt: str, n_new_obs: int):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from brax.training import checkpoint

    from humanoid_rl.stage2.warmstart import extend_normalizer, policy_surgery, value_surgery
    norm, policy, value = checkpoint.load(stage1_ckpt)[:3]
    to_np = lambda t: jax.tree.map(np.asarray, t)  # noqa: E731
    pol = policy_surgery(to_np(policy), n_old_act=12, n_new_act=29, n_new_obs=n_new_obs)
    val = value_surgery(to_np(value), n_new_obs=n_new_obs)
    c = norm.count
    count = float(c.hi) * 2 ** 32 + float(c.lo) if hasattr(c, "hi") else float(np.asarray(c))
    means, stds, svs = {}, {}, {}
    for k in norm.mean:
        m, s, v = extend_normalizer(norm.mean[k], norm.std[k], norm.summed_variance[k], count, n_new_obs)
        means[k], stds[k], svs[k] = jnp.asarray(m, jnp.float32), jnp.asarray(s, jnp.float32), jnp.asarray(v, jnp.float32)
    norm2 = norm.replace(mean=means, std=stds, summed_variance=svs)
    to_j = lambda t: jax.tree.map(lambda a: jnp.asarray(a, jnp.float32), t)  # noqa: E731
    return norm2, to_j(pol), to_j(val)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--warm-start", required=True, help="stage-1 run dir (its newest checkpoint is used)")
    ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu-tiny", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    s1.jax_compat()
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.agents.ppo import train as ppo
    from mujoco_playground import registry, wrapper
    from mujoco_playground.config import locomotion_params
    sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_rl", "humanoid_common", "humanoid_safety")]
    from humanoid_rl.stage2.reference import MotionBank
    from humanoid_rl.train.g1_track_env import N_NEW_OBS, G1TrackEnv

    ckpt = s1.abs_path(a.ckpt_dir)
    a.bank, a.warm_start = str(s1.abs_path(a.bank)), str(s1.abs_path(a.warm_start))
    ckpt.mkdir(parents=True, exist_ok=True)
    base_env = "G1JoystickFlatTerrain"
    cfg = locomotion_params.brax_ppo_config(base_env)                    # same network sizes as stage 1 (surgery)
    cfg.num_timesteps, cfg.num_envs = 400_000_000, a.num_envs
    if a.smoke:
        cfg.num_timesteps, cfg.num_evals = 5_000_000, 4
    if a.cpu_tiny:
        cfg.num_timesteps, cfg.num_envs, cfg.num_evals = 3_200, 8, 3
        cfg.batch_size, cfg.num_minibatches, cfg.unroll_length, cfg.episode_length = 8, 2, 10, 100
        cfg.num_eval_envs = 8
    if a.timesteps:
        cfg.num_timesteps = a.timesteps
    prev = s1.sessions(ckpt)
    done = sum(st for _, st in prev)
    session = ckpt / f"s{len(list(ckpt.glob('s[0-9][0-9][0-9]'))):03d}"
    remaining = cfg.num_timesteps - done
    warm = None if prev else newest_checkpoint(Path(a.warm_start))
    meta = {"env": "G1Track", "total": cfg.num_timesteps, "num_envs": cfg.num_envs, "smoke": a.smoke,
            "done_before": done, "warm_start": warm, "bank": a.bank, "devices": [str(d) for d in jax.devices()],
            "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    print(json.dumps(meta))
    if remaining <= 0:
        print("already complete")
        return
    bank = MotionBank.load(a.bank)
    env, eval_env = G1TrackEnv(bank=bank), G1TrackEnv(bank=bank)
    net = functools.partial(ppo_networks.make_ppo_networks, **cfg.network_factory)
    log = (ckpt / "progress.jsonl").open("a")
    t0 = time.time()

    def progress(step, metrics):
        row = {"step": int(step) + done, "wall_s": round(time.time() - t0, 1),
               **{k: float(v) for k, v in metrics.items()
                  if k.startswith("eval/episode_reward") or k in ("eval/walltime", "eval/avg_episode_length")}}
        if "eval/episode_level" in metrics and metrics.get("eval/avg_episode_length"):   # brax sums metrics per episode
            row["eval/level_mean"] = float(metrics["eval/episode_level"]) / float(metrics["eval/avg_episode_length"])
        log.write(json.dumps(row) + "\n")
        log.flush()
        print({k: row[k] for k in row if k in ("step", "wall_s", "eval/episode_reward", "eval/level_mean")})

    params = {k: v for k, v in cfg.to_dict().items() if k != "network_factory"}
    params.update(num_timesteps=remaining, num_evals=max(1, round(cfg.num_evals * remaining / cfg.num_timesteps)))
    restore = s1.newest_checkpoint(ckpt) if prev else None
    restore_params = warm_start_params(warm, N_NEW_OBS) if warm else None
    _, trained, _ = ppo.train(
        environment=env, eval_env=eval_env, network_factory=net, seed=a.seed + done, progress_fn=progress,
        wrap_env_fn=wrapper.wrap_for_brax_training, randomization_fn=registry.get_domain_randomizer(base_env),
        save_checkpoint_path=str(session), restore_checkpoint_path=restore, restore_params=restore_params, **params)
    s1.export(trained, env.action_size, ckpt, cfg)
    (ckpt / "DONE").write_text(json.dumps({**meta, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}))


if __name__ == "__main__":
    main()
