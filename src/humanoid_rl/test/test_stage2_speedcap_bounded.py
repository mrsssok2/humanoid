"""Bounded speed-cap penalty (committed 2026-12-01 BEFORE the code; flag --speed-cap-bounded, default OFF). INC-0066:
the 202M stage-2 run's eval episode length fell 516 -> 69 steps by 21.3M while the eval reward rose. At the warm start
the per-step reward was -0.88, and the UNBOUNDED speed_cap penalty was -0.96 of it (excess target speed summed over
29 joints, ~48 rad/s per step, x weight -1 x dt). Every extra step alive cost reward, so PPO learned to end episodes
early, which destroyed the stage-1 balance (DEV completion 1.0 -> ~0 between 5M and 21M).

Spec humanoid_rl.stage2.speedcap (xp = numpy or jax.numpy):
  SIGMA = 50.0 (rad/s, summed excess over all joints)
  bounded(xp, excess, sigma=SIGMA) = 1 - exp(-excess / sigma): 0 at no excess, < 1 always, increasing (keeps a gradient).
G1TrackEnv: cfg.stage2 speed_cap_bounded = 0.0 by default (OFF), term "speed_cap_bounded" logged as reward/speed_cap_bounded.
rl_train_stage2.py --speed-cap-bounded: speed_cap 0.0 (unbounded term off), speed_cap_bounded -1.0, so the speed-cap
  penalty is at most 1.0 x dt = 0.02 per step (the step-0 positive reward per step was +0.08); recorded as
  speed_cap_bounded in meta / DONE; cloud_run_stage2.sh --speed-cap-bounded passes it on.
The DEV speed_caps metric is unchanged (the evaluator does not read reward weights).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]


def test_bounded_values():
    from humanoid_rl.stage2.speedcap import SIGMA, bounded
    assert SIGMA == 50.0
    assert bounded(np, 0.0) == 0.0
    assert bounded(np, 50.0) == pytest.approx(1 - np.exp(-1.0))
    xs = np.array([0.0, 1.0, 10.0, 48.0, 500.0, 1e6])
    ys = bounded(np, xs)
    assert np.all(ys >= 0.0) and np.all(ys <= 1.0) and np.all(np.diff(ys) >= 0.0)
    assert bounded(np, 48.0) < 0.7                       # step-0 excess: not saturated, the gradient is still there


def test_flag_default_off_and_wiring():
    env = (ROOT / "src/humanoid_rl/humanoid_rl/train/g1_track_env.py").read_text()
    assert "speed_cap_bounded=0.0" in env
    tr = (ROOT / "scripts/rl_train_stage2.py").read_text()
    assert '"--speed-cap-bounded", action="store_true"' in tr and "speed_cap_bounded" in tr
    cloud = (ROOT / "scripts/cloud_run_stage2.sh").read_text()
    assert "--speed-cap-bounded)" in cloud


def test_per_step_penalty_budget():
    """The flag's speed-cap penalty can never cost more than 0.02 per step (weight x max term x dt)."""
    from humanoid_rl.stage2.speedcap import bounded
    w, dt = -1.0, 0.02
    assert abs(w) * float(bounded(np, 1e9)) * dt <= 0.02 + 1e-12


def test_env_logs_bounded_term():
    jax = pytest.importorskip("jax")
    pytest.importorskip("mujoco_playground")
    from humanoid_rl.stage2.reference import MotionBank
    from humanoid_rl.train.g1_track_env import G1TrackEnv, default_config
    K, T = 2, 60
    bank = MotionBank(joints=np.zeros((K, T, 29), np.float32), root_vel=np.zeros((K, T, 3), np.float32),
                      height=np.zeros((K, T), np.float32), yaw_rate=np.zeros((K, T), np.float32),
                      keypoints=np.zeros((K, T, 8, 3), np.float32), length=np.full(K, T, np.int32),
                      level=np.ones(K, np.int32), category=np.zeros(K, np.int32), ids=np.array(["a#0", "b#0"]),
                      dt=0.02, split="train")
    cfg = default_config("v4a")
    assert cfg.stage2["speed_cap_bounded"] == 0.0
    cfg.stage2.update(speed_cap=0.0, speed_cap_bounded=-1.0)
    env = G1TrackEnv(bank=bank, config=cfg, eval_mode=True)
    st = jax.jit(env.reset)(jax.random.PRNGKey(0))
    assert "reward/speed_cap_bounded" in st.metrics
    step = jax.jit(env.step)
    a = jax.numpy.ones(29)
    for i in range(6):                                    # alternating full-scale actions: target speed far above caps
        st = step(st, a * (1 if i % 2 else -1))
    v = float(st.metrics["reward/speed_cap_bounded"])
    assert 0.0 < v < 1.0 and np.isfinite(float(st.reward))
