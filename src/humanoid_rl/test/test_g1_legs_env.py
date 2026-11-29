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


# ---------------------------------------------------------------- stage-1 v2 switches (unit tests, with the code)
@pytest.fixture(scope="module")
def env_v2():
    from humanoid_rl.train.g1_legs_env import G1LegsJoystick, default_config
    return G1LegsJoystick(config=default_config("v2"))


def test_v2_wrist_gain_phase_freeze_and_mirror(env_v2):
    import jax.numpy as jnp
    m = env_v2._mj_model
    wr = [i for i in range(m.nu) if "wrist" in m.joint(m.actuator_trnid[i, 0]).name]
    assert wr and all(abs(m.actuator_gainprm[i, 0] - 20.0) < 1e-9 for i in wr)
    st = jax.jit(env_v2.reset)(jax.random.PRNGKey(0))
    info = dict(st.info)
    info["command"] = jnp.zeros(3)
    st = jax.jit(env_v2.step)(st.replace(info=info), jnp.zeros(12))
    assert np.allclose(np.asarray(st.info["phase"]), np.pi)              # gait clock frozen at zero command
    src, sign = np.asarray(env_v2._mirror_src), np.asarray(env_v2._mirror_sign)
    names = env_v2.up_names
    j = names.index("right_shoulder_roll_joint")
    assert names[src[j]] == "left_shoulder_roll_joint" and sign[j] == -1.0
    k = names.index("right_shoulder_pitch_joint")
    assert names[src[k]] == "left_shoulder_pitch_joint" and sign[k] == 1.0


def test_v1_default_unchanged():
    from humanoid_rl.train.g1_legs_env import default_config
    c = default_config()
    assert c.v2["wrist_kp"] is None and c.reward_config.scales["stand_vel"] == 0.0
    assert c.reward_config.tracking_sigma == 0.25 and c.reward_config.scales["action_rate"] == 0.0
