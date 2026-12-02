"""Stage-1 v7 legs retrain (tests committed 2026-12-02 BEFORE the code; plan section 27).
Why: the stage-2 policy p021M FAILS root_drift_per_10s (DEV 0.555 / held-out 0.477, limit 0.30) and speed_caps (0.895
of frames with a target over a safety.yaml cap, limit 0), both traced to the stage-1 v4a legs (INC-0066: step-0
excess ~48 rad/s from leg chatter; v4a: in-place turn dead zone, vx / vy rms ~0.09). Stage 1 never saw the speed caps
(only action_rate -0.05, which the policy pays and keeps chattering) and only tracked an integrated HEADING, not a path.
Spec (fine-tune from v4a 000006389760; observation unchanged, so the warm start loads):
  v7a = v4a + scales["leg_speed_cap"] = -2.0: per-step cost mean over the 12 legs of 1 - exp(-excess_j / leg_speed_sigma)
        (leg_speed_sigma 1.0 rad/s), excess_j = max(0, action_scale * |a_j - last_a_j| / dt - cap_j), cap_j from
        safety.yaml (disturbance.speed_cap). BOUNDED in [0, 1] (INC-0065 / 0066: unbounded costs teach early termination).
  v7b = v7a + scales["path_track"] = +0.5: exp(-|p - p_ref|^2 / path_sigma^2) (path_sigma 0.25 m), p_ref = the
        commanded body velocity integrated along the COMMANDED yaw (the stage-2 root-drift reference), restarted at
        the robot on a new command, |p_ref - p| clipped to path_clip_m (1.0 m) by pulling p_ref toward the robot.
  v7c = v7b with leg_speed_cap = 2 x v7a (-4.0): the weight rung (p021M kept speed_caps 0.895 under a bounded weight 1).
  Every other scale / switch = v4a. Older variants: both new scales 0.
Pure helpers (jax.numpy, also used by the env): leg_speed_excess(a, last_a, scale, dt, caps) -> (12,);
  path_update(ref, yaw_ref, pos, yaw, cmd, new_cmd, dt, clip) -> (ref, yaw_ref)."""
from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("mujoco_playground")


@pytest.fixture(scope="module")
def env_v7c():
    from humanoid_rl.train.g1_legs_env import G1LegsJoystick, default_config
    return G1LegsJoystick(config=default_config("v7c"))


def test_v7_ladder_configs():
    from humanoid_rl.train.g1_legs_env import default_config
    from humanoid_rl.train.variants import VARIANTS
    assert {"v7a", "v7b", "v7c"} <= set(VARIANTS)
    for old in ("v1", "v2", "v3", "v4a", "v4b", "v4c"):
        s = default_config(old).reward_config.scales
        assert s["leg_speed_cap"] == 0.0 and s["path_track"] == 0.0
    c4, a, b, c = (default_config(v) for v in ("v4a", "v7a", "v7b", "v7c"))
    s4, sa, sb, sc = (x.reward_config.scales for x in (c4, a, b, c))
    assert sa["leg_speed_cap"] == -2.0 and sa["path_track"] == 0.0
    assert sb["leg_speed_cap"] == sa["leg_speed_cap"] and sb["path_track"] == 0.5
    assert sc["leg_speed_cap"] == 2 * sa["leg_speed_cap"] and sc["path_track"] == sb["path_track"]
    for k in s4:                                                       # everything else = v4a
        if k not in ("leg_speed_cap", "path_track"):
            assert sa[k] == s4[k] and sb[k] == s4[k] and sc[k] == s4[k], k
    for x in (a, b, c):
        assert dict(x.v3) == dict(c4.v3) and dict(x.v4) == dict(c4.v4) and dict(x.v2) == dict(c4.v2)
        assert x.v7["leg_speed_sigma"] == 1.0 and x.v7["path_sigma"] == 0.25 and x.v7["path_clip_m"] == 1.0


def test_leg_speed_excess_uses_safety_caps():
    import jax.numpy as jnp
    from humanoid_rl import disturbance as dist
    from humanoid_rl.train.g1_legs_env import leg_speed_excess
    caps = np.array([dist.speed_cap(n) for n in dist.LEGS])
    assert caps.min() >= 5.0 and caps.max() <= 6.0                      # safety.yaml legs: hip 5, knee / ankle 6
    last = np.zeros(12)
    a = np.zeros(12)
    a[0], a[3] = 0.3, -0.1                                             # 0.5 * 0.3 / 0.02 = 7.5 rad/s; 2.5 rad/s
    ex = np.asarray(leg_speed_excess(jnp.asarray(a), jnp.asarray(last), 0.5, 0.02, jnp.asarray(caps)))
    assert ex[0] == pytest.approx(7.5 - caps[0], abs=1e-5) and ex[3] == 0.0 and np.all(ex[1:3] == 0) and np.all(ex[4:] == 0)
    assert np.all(np.asarray(leg_speed_excess(jnp.asarray(a), jnp.asarray(a), 0.5, 0.02, jnp.asarray(caps))) == 0)


def test_path_update():
    import jax.numpy as jnp
    from humanoid_rl.train.g1_legs_env import path_update
    pos, yaw = jnp.array([1.0, 2.0]), jnp.array(0.3)
    ref, yr = path_update(jnp.array([9.0, 9.0]), jnp.array(-1.0), pos, yaw, jnp.array([0.5, 0.0, 0.2]), True, 0.02, 1.0)
    assert np.allclose(ref, pos) and float(yr) == pytest.approx(0.3)   # new command: restart at the robot
    ref2, yr2 = path_update(ref, yr, pos, yaw, jnp.array([0.5, 0.0, 0.2]), False, 0.02, 1.0)
    assert float(yr2) == pytest.approx(0.3 + 0.02 * 0.2)               # commanded yaw integrates
    exp = np.asarray(pos) + 0.02 * 0.5 * np.array([np.cos(0.3 + 0.004), np.sin(0.3 + 0.004)])
    assert np.allclose(ref2, exp, atol=1e-6)                           # along the commanded (new) yaw
    far, _ = path_update(jnp.array([5.0, 2.0]), yr, pos, yaw, jnp.zeros(3), False, 0.02, 1.0)
    assert np.allclose(far, [2.0, 2.0], atol=1e-6)                     # error clipped to 1 m, toward the robot


def test_v7_reward_terms(env_v7c):
    import jax.numpy as jnp
    from humanoid_rl import disturbance as dist
    e = env_v7c
    st = jax.jit(e.step)(jax.jit(e.reset)(jax.random.PRNGKey(3)), jnp.zeros(12))
    caps = np.array([dist.speed_cap(n) for n in dist.LEGS])
    info = dict(st.info)
    info["last_act"] = jnp.zeros(12)
    legs = np.zeros(12)
    legs[1] = 0.4                                                      # 0.5 * 0.4 / 0.02 = 10 rad/s
    full = e.full_action(jnp.asarray(legs), info["ub_target"])
    r = e._get_reward(st.data, full, info, st.metrics, jnp.zeros(()), jnp.zeros(2, bool), jnp.ones(2, bool))
    want = (1 - np.exp(-(10.0 - caps[1]) / 1.0)) / 12.0
    assert float(r["leg_speed_cap"]) == pytest.approx(want, abs=1e-4) and 0.0 <= float(r["leg_speed_cap"]) <= 1.0
    p = np.asarray(st.data.qpos[0:2])
    info["path_ref"] = jnp.asarray(p + np.array([0.1, 0.0]))
    r = e._get_reward(st.data, full, info, st.metrics, jnp.zeros(()), jnp.zeros(2, bool), jnp.ones(2, bool))
    assert float(r["path_track"]) == pytest.approx(np.exp(-0.01 / 0.25 ** 2), abs=1e-4)


def test_v7_obs_unchanged_and_runs_in_the_brax_wrapper(env_v7c):
    import jax.numpy as jnp
    from mujoco_playground import registry, wrapper
    from humanoid_rl.train.g1_legs_env import G1LegsJoystick, default_config
    n4 = G1LegsJoystick(config=default_config("v4a")).reset(jax.random.PRNGKey(0)).obs["state"].shape[-1]
    assert env_v7c.reset(jax.random.PRNGKey(0)).obs["state"].shape[-1] == n4    # v4a warm start loads
    rand = registry.get_domain_randomizer("G1JoystickFlatTerrain")
    w = wrapper.wrap_for_brax_training(env_v7c, episode_length=20, action_repeat=1,
                                       randomization_fn=lambda m: rand(m, jax.random.split(jax.random.PRNGKey(0), 4)))
    st = jax.jit(w.reset)(jax.random.split(jax.random.PRNGKey(1), 4))
    step = jax.jit(w.step)
    for i in range(25):                                                # crosses one autoreset
        st = step(st, 0.3 * jnp.sin(jnp.arange(48.0).reshape(4, 12) + i))
    sc = env_v7c._config.reward_config.scales                         # metrics hold SCALED terms (Playground)
    for k in ("leg_speed_cap", "path_track"):
        v = np.asarray(st.metrics[f"reward/{k}"]) / sc[k]
        assert np.all(np.isfinite(v)) and np.all(v >= 0) and np.all(v <= 1.0 + 1e-6)
    assert np.all(np.isfinite(np.asarray(st.reward)))
