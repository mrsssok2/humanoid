"""Held-out tests (committed before the code): stage-2 tracking env (JAX, Playground stock G1). Skipped without jax;
run on CPU ONLY:  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= .venv-train/bin/python -m pytest -o addopts=--import-mode=importlib \
                  -q -p no:cacheprovider src/humanoid_rl/test/test_g1_track_env.py
Spec (humanoid_rl.train.g1_track_env.G1TrackEnv(bank=MotionBank)):
  * action (29) = [legs 12 (stage-1 semantics: default + action_scale * a), upper 17 (residual around the reference:
    target = ref + residual_scale * a)]; a = 0 on the upper body -> upper motor targets == the (ramped) reference.
  * obs["state"] = the stage-1 state observation (same size, first) + 109 new entries at the END (92 reference features
    + 17 last upper residual) -> warm-start surgery compatible. Same for "privileged_state".
  * causal: changing reference frames AFTER the current time never changes the observation.
  * the stage-1 command slot carries the reference root velocity (body frame) - set in info["command"].
  * clip end -> done; a new clip starts on the next step (per-env curriculum in info, kept across autoresets).
"""
from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("mujoco_playground")


def toy_bank(T=60, K=4, future_bump=0.0, t_cut=None):
    from humanoid_rl.stage2.reference import MotionBank
    rng = np.random.default_rng(0)
    q = rng.uniform(-0.2, 0.2, size=(K, T, 29)).astype(np.float32)
    if t_cut is not None:
        q[:, t_cut:, :] += future_bump
    return MotionBank(joints=q, root_vel=np.zeros((K, T, 3), np.float32), height=np.full((K, T), 0.0, np.float32),
                      yaw_rate=np.zeros((K, T), np.float32), keypoints=np.zeros((K, T, 8, 3), np.float32),
                      length=np.full(K, T, np.int32), level=np.array([1, 1, 2, 3], np.int32),
                      category=np.array([0, 1, 2, 3], np.int32), ids=np.array(["a", "b", "c", "d"]), dt=0.02)


@pytest.fixture(scope="module")
def env():
    from humanoid_rl.train.g1_track_env import G1TrackEnv
    return G1TrackEnv(bank=toy_bank())


def test_sizes_and_upper_follows_reference(env):
    from humanoid_rl.train.g1_legs_env import G1LegsJoystick
    st = jax.jit(env.reset)(jax.random.PRNGKey(0))
    n1 = G1LegsJoystick().reset(jax.random.PRNGKey(0)).obs["state"].shape[0]
    assert env.action_size == 29
    assert st.obs["state"].shape[0] == n1 + 109
    st = jax.jit(env.step)(st, jax.numpy.zeros(29))
    up = np.asarray(env._up_idx)
    ref = np.asarray(st.info["ref_upper_target"])
    assert np.allclose(np.asarray(st.info["motor_targets"])[up], ref, atol=1e-5)
    assert np.all(np.isfinite(np.asarray(st.obs["state"])))


def test_causal_observation():
    from humanoid_rl.train.g1_track_env import G1TrackEnv
    a = G1TrackEnv(bank=toy_bank())
    b = G1TrackEnv(bank=toy_bank(future_bump=0.3, t_cut=20))      # differs only from frame 20 on
    sa, sb = jax.jit(a.reset)(jax.random.PRNGKey(3)), jax.jit(b.reset)(jax.random.PRNGKey(3))
    step_a, step_b = jax.jit(a.step), jax.jit(b.step)
    for k in range(8):                                             # stays well before frame 20 (ramp-slowed playback)
        sa, sb = step_a(sa, jax.numpy.zeros(29)), step_b(sb, jax.numpy.zeros(29))
        assert float(sa.info["ref_t"]) < 19
        assert np.allclose(np.asarray(sa.obs["state"]), np.asarray(sb.obs["state"]), atol=1e-6)


def test_clip_end_is_done(env):
    st = jax.jit(env.reset)(jax.random.PRNGKey(5))
    step = jax.jit(env.step)
    seen_done = False
    for _ in range(140):                       # 60 frames, extra-slow x1.5 -> ~90 steps
        st = step(st, jax.numpy.zeros(29))
        if float(st.done) > 0:
            seen_done = True
            break
    assert seen_done
