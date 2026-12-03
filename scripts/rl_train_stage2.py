#!/usr/bin/env python3
"""RL phase 2, STAGE 2 training: full-body imitation of the CMU motion bank (G1TrackEnv), warm-started from the
stage-1 policy by network surgery, per-env curriculum. Colab free (debug, smoke) / RunPod A100 (speed test, ONE full
run - only with the user's OK, via scripts/runpod_train.sh). RESUMABLE like stage 1 (session dirs s000, s001, ...).

    python scripts/rl_train_stage2.py --ckpt-dir DIR --bank TRAIN.npz --warm-start STAGE1_RUN_DIR --base-variant v4a
           [--smoke | --cpu-tiny] [--timesteps N] [--num-envs 2048]

--base-variant: the stage-1 variant of the warm-start run (checked against its DONE); the stage-2 env is built on that
variant's stage-1 settings (g1_track_env.default_config(variant)) and the export records it (meta.base_variant).
--export-warm-start (off by default): export the stage-2 policy AS IT IS AT STEP 0 (stage-1 legs, upper residual 0) to
CKPT/export/policy.json + CKPT/WARM_EXPORT (never DONE), train nothing - the zero-policy DEV sanity check (--bank unused).
Warm start: the checkpoint the stage-1 DEV eval judged (DONE exported_from; else the newest) -> policy_surgery / value_surgery / extend_normalizer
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


def check_base_variant(run_dir, variant):
    done = Path(run_dir) / "DONE"
    if not done.exists():
        raise SystemExit(f"{run_dir} has no DONE: not a finished stage-1 run")
    v = json.loads(done.read_text()).get("variant")
    if v != variant:
        raise SystemExit(f"--base-variant {variant} but the stage-1 run {run_dir} was trained as {v!r}")


def warm_start_checkpoint(run_dir):
    """The checkpoint the stage-1 DEV eval judged (DONE exported_from), else the run's newest. A run downloaded from a
    cloud box records the box's path: then the same sNNN/<step> folder inside run_dir is used."""
    d = json.loads((Path(run_dir) / "DONE").read_text())
    if not d.get("exported_from"):
        return newest_checkpoint(run_dir)
    p = Path(d["exported_from"])
    return str(p) if p.exists() else str(Path(run_dir).absolute() / p.parent.name / p.name)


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


def stage2_init_params(ckpt_path: str, base_variant: str):
    """Fine-tune start (--init-from-stage2): a stage-2 checkpoint's own (normalizer, policy, value), no surgery. Its run
    (ckpt/../..) must be a stage-2 run of the same stage-1 base variant."""
    import jax
    import jax.numpy as jnp
    from brax.training import checkpoint
    run = Path(ckpt_path).resolve().parents[1]
    done = run / "DONE"
    if not done.exists():
        raise SystemExit(f"--init-from-stage2: {run} has no DONE (not a finished stage-2 run)")
    d = json.loads(done.read_text())
    if d.get("env") != "G1Track" or d.get("base_variant") != base_variant:
        raise SystemExit(f"--init-from-stage2: {run} is env {d.get('env')!r} / base {d.get('base_variant')!r}, "
                         f"need G1Track / {base_variant}")
    norm, policy, value = checkpoint.load(str(ckpt_path))[:3]
    return norm, jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), policy), \
        jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--bank", default=None, help="training motion bank (--split train); required unless --export-warm-start")
    ap.add_argument("--warm-start", required=True, help="stage-1 run dir (DONE exported_from, else its newest checkpoint)")
    ap.add_argument("--base-variant", required=True, help="the stage-1 variant of --warm-start (e.g. v4a)")
    ap.add_argument("--timesteps", type=s1.parse_steps, default=None, help="total steps (200e6 or 200000000)")
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu-tiny", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--export-warm-start", action="store_true", help="export the step-0 stage-2 policy, no training")
    ap.add_argument("--root-track", action="store_true",
                    help="root position / heading tracking + standing-still drift rewards (default off; plan section 22)")
    ap.add_argument("--speed-cap-bounded", action="store_true",
                    help="bounded speed-cap penalty 1 - exp(-excess/50), weight -1; unbounded term off (default off; INC-0066)")
    ap.add_argument("--root-track-linear", action="store_true",
                    help="root tracking with LINEAR position / heading penalties (no saturation) + standing drift (default off)")
    ap.add_argument("--gate-in-env", action="store_true",
                    help="train under the live RLGate's clamp + rate limit from safety.yaml (default off; INC-0071)")
    ap.add_argument("--init-from-stage2", default=None,
                    help="fine-tune from this stage-2 checkpoint folder (e.g. p021M) instead of the stage-1 warm start")
    ap.add_argument("--raw-speed-penalty", type=float, default=0.0,
                    help="round 3: weight of the per-joint raw-speed near-count penalty (needs --gate-in-env; default off)")
    a = ap.parse_args()
    if a.raw_speed_penalty and not a.gate_in_env:
        ap.error("--raw-speed-penalty needs --gate-in-env")
    if not a.bank and not a.export_warm_start:
        ap.error("--bank is required for training")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    s1.jax_compat()
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.agents.ppo import train as ppo
    from mujoco_playground import registry, wrapper
    from mujoco_playground.config import locomotion_params
    sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_rl", "humanoid_common", "humanoid_safety")]
    from humanoid_rl.stage2.reference import MotionBank
    from humanoid_rl.train.g1_track_env import N_NEW_OBS, G1TrackEnv, default_config

    ckpt = s1.abs_path(a.ckpt_dir)
    a.warm_start = str(s1.abs_path(a.warm_start))
    ckpt.mkdir(parents=True, exist_ok=True)
    if a.export_warm_start:
        check_base_variant(a.warm_start, a.base_variant)
        warm = warm_start_checkpoint(a.warm_start)
        s1.export(warm_start_params(warm, N_NEW_OBS), 29, ckpt, {})
        pj = ckpt / "export/policy.json"
        exp = json.loads(pj.read_text())
        exp.setdefault("meta", {}).update(base_variant=a.base_variant, step0=True, warm_start=warm)
        pj.write_text(json.dumps(exp))
        (ckpt / "WARM_EXPORT").write_text(json.dumps({"base_variant": a.base_variant, "warm_start": warm,
                                                      "made": time.strftime("%Y-%m-%dT%H:%M:%S")}))
        print(f"step-0 stage-2 policy (stage-1 legs, upper residual 0) exported to {pj}")
        return
    a.bank = str(s1.abs_path(a.bank))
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
    check_base_variant(a.warm_start, a.base_variant)
    init_s2 = str(s1.abs_path(a.init_from_stage2)) if a.init_from_stage2 else None
    warm = None if prev or init_s2 else warm_start_checkpoint(a.warm_start)
    meta = {"env": "G1Track", "base_variant": a.base_variant, "gate_in_env": a.gate_in_env,
            "raw_speed_penalty": a.raw_speed_penalty,
            "init_from_stage2": init_s2, "root_track": a.root_track, "root_track_linear": a.root_track_linear, "speed_cap_bounded": a.speed_cap_bounded, "total": cfg.num_timesteps, "num_envs": cfg.num_envs, "smoke": a.smoke,
            "done_before": done, "warm_start": warm, "bank": a.bank, "devices": [str(d) for d in jax.devices()],
            "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    print(json.dumps(meta))
    if remaining <= 0:
        print("already complete")
        return
    bank = MotionBank.load(a.bank)
    if bank.split != "train":
        raise SystemExit(f"training bank split is {bank.split!r}: build it with build_motion_bank.py --split train")
    def env_config():
        c = default_config(a.base_variant)
        if a.root_track:
            c.stage2.update(root_pos=1.0, root_heading=0.5, stand_drift=-1.0)
        if a.speed_cap_bounded:
            c.stage2.update(speed_cap=0.0, speed_cap_bounded=-1.0)
        if a.root_track_linear:
            c.stage2.update(root_pos=0.0, root_heading=0.0, root_pos_lin=-1.0, root_heading_lin=-0.5, stand_drift=-1.0)
        if a.gate_in_env:
            c.stage2.update(gate=1.0)
        if a.raw_speed_penalty:
            c.stage2.update(raw_speed_count=-a.raw_speed_penalty)
        return c

    env, eval_env = (G1TrackEnv(bank=bank, config=env_config()) for _ in range(2))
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
    if init_s2 and not prev:                 # fine-tune: only when this run has no own session yet
        restore_params = stage2_init_params(init_s2, a.base_variant)
    _, trained, _ = ppo.train(
        environment=env, eval_env=eval_env, network_factory=net, seed=a.seed + done, progress_fn=progress,
        wrap_env_fn=wrapper.wrap_for_brax_training, randomization_fn=registry.get_domain_randomizer(base_env),
        save_checkpoint_path=str(session), restore_checkpoint_path=restore, restore_params=restore_params, **params)
    s1.export(trained, env.action_size, ckpt, cfg)
    pj = ckpt / "export/policy.json"
    exp = json.loads(pj.read_text())
    exp.setdefault("meta", {}).update(base_variant=a.base_variant, root_track=a.root_track,
                                      root_track_linear=a.root_track_linear, speed_cap_bounded=a.speed_cap_bounded,
                                      gate_in_env=a.gate_in_env, init_from_stage2=init_s2,
                                      raw_speed_penalty=a.raw_speed_penalty)
    pj.write_text(json.dumps(exp))
    (ckpt / "DONE").write_text(json.dumps({**meta, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}))


if __name__ == "__main__":
    main()
