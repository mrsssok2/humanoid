"""Held-out tests (committed before the code): legs-only policy + upper-body disturbance generator (design 2026-11-29).

Spec:
  * humanoid_rl.disturbance:
      - UPPER_BODY (G1+: waist 3, arms 14, neck 2 = 19 names), LEGS (12 names);
      - Limits(names) -> lo, hi (the safety.yaml-tightened joint limits) and caps (safety.yaml speed caps), arrays in name order;
      - step(xp, target, goal, speed, dt, lo, hi) -> new target: moves each joint toward its goal by at most speed*dt,
        always inside [lo, hi]; works with numpy (host tests) and jax.numpy (training env) alike;
      - Generator(names, seed, kind, ...) for host eval: .sequence(T, dt) -> (T, len(names)) targets for the profile kinds of
        eval_commands.yaml `upper_body` (hold_default, random_goals, scripted, clips); every sequence stays in [lo, hi]
        and its per-step speed never exceeds the caps;
      - scripted keys: 'lo' / 'hi' = that joint's limit, numbers = radians (clipped to the limits), {} = default pose;
      - clips: upper-body columns of a Clip, slowed with min_time_scale, resampled to dt.
  * humanoid_rl.env.G1Env: action (12) drives LEG actuators only; the upper-body actuators get the generator's targets;
    env.set_upper_body_profile(gen) replaces the generator (eval); info["upper_target"] (19) is what was commanded.
  * Training uses seeds < 1000 and NOT the held-out CMU subjects; eval seeds >= 1000 (enforced by humanoid_rl.disturbance
    TRAIN_SEED_MAX / HELDOUT_CMU_SUBJECTS).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
MESHES = ROOT / "src/humanoid_description/meshes"
EVAL = yaml.safe_load((ROOT / "src/humanoid_rl/eval/eval_commands.yaml").read_text())
needs_meshes = pytest.mark.skipif(not any(MESHES.glob("*.STL")), reason="meshes not fetched")


def test_name_sets():
    from humanoid_rl.disturbance import LEGS, UPPER_BODY
    from humanoid_rl.mjcf import expected_limits
    assert len(LEGS) == 12 and len(UPPER_BODY) == 19
    assert set(LEGS) | set(UPPER_BODY) == set(expected_limits()) and not set(LEGS) & set(UPPER_BODY)


def test_step_respects_speed_and_limits_numpy():
    from humanoid_rl.disturbance import UPPER_BODY, Limits, step
    L = Limits(UPPER_BODY)
    rng = np.random.default_rng(0)
    tgt = np.clip(np.zeros(19), L.lo, L.hi)
    dt = 0.02
    for _ in range(500):
        goal = rng.uniform(L.lo - 0.5, L.hi + 0.5)          # even goals outside the range
        speed = rng.uniform(0, 1.5) * L.caps                 # even speeds above the caps are clipped by the caller
        new = step(np, tgt, goal, np.minimum(speed, L.caps), dt, L.lo, L.hi)
        assert np.all(new >= L.lo - 1e-12) and np.all(new <= L.hi + 1e-12)
        assert np.all(np.abs(new - tgt) <= L.caps * dt + 1e-12)
        tgt = new


@pytest.mark.parametrize("profile", sorted(k for k, v in EVAL["upper_body"].items() if v["kind"] != "clips"))
def test_eval_profiles_in_range_and_under_caps(profile):
    from humanoid_rl.disturbance import UPPER_BODY, Generator, Limits
    L = Limits(UPPER_BODY)
    spec = EVAL["upper_body"][profile]
    seeds = spec.get("seeds", [1000])
    dt = 0.02
    for seed in seeds:
        seq = Generator(UPPER_BODY, seed=seed, **spec).sequence(int(12 / dt), dt)
        assert seq.shape == (600, 19)
        assert np.all(seq >= L.lo - 1e-9) and np.all(seq <= L.hi + 1e-9)
        v = np.abs(np.diff(seq, axis=0)) / dt
        assert np.all(v <= L.caps + 1e-9), profile


def test_scripted_profiles_reach_their_keys():
    from humanoid_rl.disturbance import UPPER_BODY, Generator, Limits
    L = Limits(UPPER_BODY)
    seq = Generator(UPPER_BODY, seed=1000, **EVAL["upper_body"]["waist_yaw_sweep"]).sequence(500, 0.02)
    k = UPPER_BODY.index("waist_yaw_joint")
    assert seq[:, k].max() == pytest.approx(L.hi[k]) and seq[:, k].min() == pytest.approx(L.lo[k])


def test_random_goals_actually_move():
    from humanoid_rl.disturbance import UPPER_BODY, Generator
    seq = Generator(UPPER_BODY, seed=1000, kind="random_goals").sequence(500, 0.02)
    assert np.ptp(seq, axis=0).max() > 0.5


def test_seed_split_enforced():
    from humanoid_rl.disturbance import HELDOUT_CMU_SUBJECTS, TRAIN_SEED_MAX, UPPER_BODY, Generator
    assert TRAIN_SEED_MAX == 1000 and set(HELDOUT_CMU_SUBJECTS) == {"35", "16"}
    with pytest.raises(ValueError):
        Generator(UPPER_BODY, seed=5, kind="random_goals", split="eval")
    with pytest.raises(ValueError):
        Generator(UPPER_BODY, seed=1000, kind="random_goals", split="train")


def test_clip_profile_slowed_under_caps():
    from humanoid_common.clip import Clip
    from humanoid_rl.disturbance import UPPER_BODY, Generator, Limits
    L = Limits(UPPER_BODY)
    t = np.arange(0, 2, 1 / 30)
    q = np.zeros((len(t), 19))
    q[:, UPPER_BODY.index("left_shoulder_pitch_joint")] = -1.5 * np.sin(2 * np.pi * 2 * t)    # ~19 rad/s peak
    seq = Generator(UPPER_BODY, seed=1000, kind="clips", clips=[Clip(UPPER_BODY, t, q, {})]).sequence(400, 0.02)
    v = np.abs(np.diff(seq, axis=0)) / 0.02
    assert np.all(v <= L.caps + 1e-9) and np.ptp(seq[:, UPPER_BODY.index("left_shoulder_pitch_joint")]) > 1.0


@needs_meshes
def test_env_action_drives_legs_only():
    from humanoid_rl.disturbance import LEGS, UPPER_BODY, Generator
    from humanoid_rl.env import EnvConfig, G1Env
    env = G1Env(EnvConfig())
    env.reset(seed=0)
    env.set_upper_body_profile(Generator(UPPER_BODY, seed=1000, kind="hold_default"))
    _, _, _, info_a = env.step(np.full(12, 1.0))
    ctrl_a = env.data.ctrl.copy()
    env.reset(seed=0)
    env.set_upper_body_profile(Generator(UPPER_BODY, seed=1000, kind="hold_default"))
    _, _, _, info_b = env.step(np.full(12, -1.0))
    ctrl_b = env.data.ctrl.copy()
    up = [env.model.actuator(n).id for n in UPPER_BODY]
    legs = [env.model.actuator(n).id for n in LEGS]
    assert np.allclose(ctrl_a[up], ctrl_b[up])                # the action never reaches an upper-body actuator
    assert not np.allclose(ctrl_a[legs], ctrl_b[legs])
    assert len(info_a["upper_target"]) == 19


@needs_meshes
def test_env_upper_body_follows_profile():
    from humanoid_rl.disturbance import UPPER_BODY, Generator
    from humanoid_rl.env import EnvConfig, G1Env
    env = G1Env(EnvConfig())
    env.reset(seed=0)
    gen = Generator(UPPER_BODY, seed=1000, **EVAL["upper_body"]["arms_overhead_fast"])
    env.set_upper_body_profile(gen)
    seq = gen.sequence(50, env.cfg.ctrl_dt)
    for k in range(50):
        _, _, _, info = env.step(np.zeros(12))
        assert np.allclose(info["upper_target"], seq[k])
