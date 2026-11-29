"""Legs-only Playground env (JAX). Skipped in .venv (no jax); run on CPU in the training venv:
    .venv-train/bin/python -m pytest -o addopts="" -q -p no:cacheprovider src/humanoid_rl/test/test_g1_legs_env.py
Checks the design properties on the REAL env: 12 actions; the policy never reaches an upper-body actuator; the
upper-body targets stay in range and under the safety.yaml caps; a few steps run (no NaN)."""
from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("mujoco_playground")


@pytest.fixture(scope="module")
def env():
    from humanoid_rl.train.g1_legs_env import G1LegsJoystick
    return G1LegsJoystick()


def test_action_size_and_obs(env):
    st = jax.jit(env.reset)(jax.random.PRNGKey(0))
    assert env.action_size == 12
    assert len(env.up_names) == 17 and "neck_yaw_joint" not in env.up_names
    assert np.all(np.isfinite(np.asarray(st.obs["state"])))


def test_policy_never_drives_upper_body(env):
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    a = step(reset(jax.random.PRNGKey(1)), jax.numpy.ones(12))
    b = step(reset(jax.random.PRNGKey(1)), -jax.numpy.ones(12))
    up = np.asarray(env._up_idx)
    legs = np.asarray(env._leg_idx)
    ta, tb = np.asarray(a.info["motor_targets"]), np.asarray(b.info["motor_targets"])
    assert np.allclose(ta[up], tb[up]) and not np.allclose(ta[legs], tb[legs])


def test_upper_body_in_range_and_under_caps(env):
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    lo, hi, caps = (np.asarray(x) for x in (env._up_lo, env._up_hi, env._up_caps))
    for seed in range(3):
        st = reset(jax.random.PRNGKey(seed))
        prev = np.asarray(st.info["ub_target"])
        for _ in range(100):
            st = step(st, jax.numpy.zeros(12))
            cur = np.asarray(st.info["ub_target"])
            assert np.all(cur >= lo - 1e-6) and np.all(cur <= hi + 1e-6)
            assert np.all(np.abs(cur - prev) <= caps * env.dt + 1e-5)
            prev = cur
        assert np.all(np.isfinite(np.asarray(st.data.qpos)))
