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


# ---------------------------------------------------------------- stage-1 v3 switches (INC-0052 / INC-0053; tests first)
@pytest.fixture(scope="module")
def env_v3():
    from humanoid_rl.train.g1_legs_env import G1LegsJoystick, default_config
    return G1LegsJoystick(config=default_config("v3"))


def test_v3_config_is_v2_plus_the_new_terms():
    from humanoid_rl.train.g1_legs_env import default_config
    c2, c3 = default_config("v2"), default_config("v3")
    for k in ("wrist_kp", "freeze_phase_at_zero_cmd", "phase_reward_command_only", "zero_cmd_prob"):
        assert c3.v2[k] == c2.v2[k]                                     # v3 keeps every v2 fix
    s = c3.reward_config.scales
    assert s["tracking_heading"] > 0 and s["stand_anchor"] < 0 and s["yaw_rate_change"] < 0
    assert 0 < c3.v3["pure_turn_prob"] < 0.5 and 0 < c3.v3["long_hold_prob"] < 1
    assert c3.v3["heading_err_clip"] > 0 and c3.v3["long_hold_s"] > c3.upper_body["hold_s"][1]
    for c in (default_config("v1"), c2):                                # older variants: new terms off
        assert c.reward_config.scales["tracking_heading"] == 0.0 and c.reward_config.scales["stand_anchor"] == 0.0
        assert c.reward_config.scales["yaw_rate_change"] == 0.0 and c.v3["pure_turn_prob"] == 0.0


def test_v3_heading_reference_integrates_the_command_and_is_clipped(env_v3):
    """err_t = clip(err_{t-1} + (wz_cmd - wz_pelvis) * dt, +-clip); 0 again when the command changes.
    (A zero-action robot topples and spins, so the test checks the rule step by step, not a sign.)"""
    import jax.numpy as jnp
    reset, step = jax.jit(env_v3.reset), jax.jit(env_v3.step)
    st = reset(jax.random.PRNGKey(3))
    info = dict(st.info)
    info["command"] = jnp.array([0.0, 0.0, 0.5])
    st = st.replace(info=info)
    clip = env_v3._config.v3["heading_err_clip"]
    for _ in range(60):
        prev = float(st.info["heading_err"])
        st = step(st, jnp.zeros(12))
        wz = float(env_v3.get_gyro(st.data, "pelvis")[2])
        want = float(np.clip(prev + (0.5 - wz) * env_v3.dt, -clip, clip))
        assert abs(float(st.info["heading_err"]) - want) < 1e-4
    info = dict(st.info)
    info["command"] = jnp.array([0.0, 0.0, 0.5])
    info["step"] = jnp.array(501)                         # Playground re-samples the command after step 500
    st = step(st.replace(info=info), jnp.zeros(12))
    if not np.allclose(np.asarray(st.info["command"]), [0.0, 0.0, 0.5]):
        assert float(st.info["heading_err"]) == 0.0


def test_v3_pure_turn_commands(env_v3):
    cmds = np.asarray(jax.vmap(env_v3.sample_command)(jax.random.split(jax.random.PRNGKey(0), 4000)))
    pure = (np.abs(cmds[:, 0]) < 1e-6) & (np.abs(cmds[:, 1]) < 1e-6) & (np.abs(cmds[:, 2]) > 1e-6)
    p = env_v3._config.v3["pure_turn_prob"]
    assert abs(pure.mean() - p) < 0.04, pure.mean()
    assert np.all(np.abs(cmds[pure, 2]) <= env_v3._config.ang_vel_yaw[1] + 1e-6)


def test_v3_stand_anchor_and_yaw_rate_change(env_v3):
    import jax.numpy as jnp
    reset, step = jax.jit(env_v3.reset), jax.jit(env_v3.step)
    st = reset(jax.random.PRNGKey(4))
    info = dict(st.info)
    info["command"] = jnp.zeros(3)
    st = step(st.replace(info=info), jnp.zeros(12))
    a0 = np.asarray(st.info["stand_anchor"])
    # move the base 0.4 m: the anchor stays, the cost (scaled, negative) grows with the distance
    d = st.data.replace(qpos=st.data.qpos.at[0].add(0.4))
    r = env_v3._get_reward(d, jnp.zeros(12), st.info, st.metrics, jnp.zeros(()), jnp.zeros(2, bool), jnp.ones(2, bool))
    assert abs(float(r["stand_anchor"]) - min(0.4, env_v3._config.v3["anchor_clip_m"])) < 0.05
    assert np.allclose(np.asarray(step(st, jnp.zeros(12)).info["stand_anchor"]), a0)
    info = dict(st.info)
    info["last_wz"] = jnp.array(1.0)
    r = env_v3._get_reward(st.data, jnp.zeros(12), info, st.metrics, jnp.zeros(()), jnp.zeros(2, bool), jnp.ones(2, bool))
    wz = float(env_v3.get_gyro(st.data, "pelvis")[2])
    assert abs(float(r["yaw_rate_change"]) - (wz - 1.0) ** 2) < 1e-4


def test_v3_long_holds(env_v3):
    sts = jax.vmap(jax.jit(env_v3.reset))(jax.random.split(jax.random.PRNGKey(5), 2000))
    lh = np.asarray(sts.info["ub_long_hold"])
    assert abs(lh.mean() - env_v3._config.v3["long_hold_prob"]) < 0.05


def test_v3_runs_inside_the_brax_training_wrapper(env_v3):
    """What PPO runs: domain randomisation + episode / autoreset wrapper, batched reset and steps (catches metric /
    info structure mismatches like the stage-2 one before a paid GPU run)."""
    import jax.numpy as jnp
    from mujoco_playground import registry, wrapper
    rand = registry.get_domain_randomizer("G1JoystickFlatTerrain")
    w = wrapper.wrap_for_brax_training(env_v3, episode_length=20, action_repeat=1,
                                       randomization_fn=lambda m: rand(m, jax.random.split(jax.random.PRNGKey(0), 4)))
    st = jax.jit(w.reset)(jax.random.split(jax.random.PRNGKey(1), 4))
    step = jax.jit(w.step)
    for _ in range(25):                                   # crosses one autoreset (episode_length 20)
        st = step(st, jnp.zeros((4, 12)))
    for k in ("tracking_heading", "stand_anchor", "yaw_rate_change"):
        assert np.all(np.isfinite(np.asarray(st.metrics[f"reward/{k}"])))
    assert np.all(np.isfinite(np.asarray(st.reward)))


def test_reset_from_rest_zeroes_the_initial_base_velocity(env_v3):
    """INC-0056 (user decision 2026-11-30): nominal stand-drift episodes start from rest. Everything else of the
    reset (pose, joint scaling, gait clock, upper-body state) stays as in reset()."""
    key = jax.random.PRNGKey(7)
    a, b = jax.jit(env_v3.reset)(key), jax.jit(env_v3.reset_from_rest)(key)
    assert np.abs(np.asarray(a.data.qvel[:6])).max() > 0.05              # Playground's reset: U(-0.5, 0.5)
    assert np.allclose(np.asarray(b.data.qvel[:6]), 0.0)
    assert np.allclose(np.asarray(a.data.qpos), np.asarray(b.data.qpos))
    assert np.allclose(np.asarray(a.data.qvel[6:]), np.asarray(b.data.qvel[6:]))
    assert np.allclose(np.asarray(env_v3.get_local_linvel(b.data, "pelvis")), 0.0, atol=1e-4)
    assert np.allclose(np.asarray(env_v3.get_gyro(b.data, "pelvis")), 0.0, atol=1e-4)
    c = jax.jit(env_v3.reset_from_rest)(key, jax.numpy.array(False))   # traced flag off: the old start, unchanged
    assert np.allclose(np.asarray(c.data.qvel), np.asarray(a.data.qvel))
    assert np.allclose(np.asarray(c.obs["state"]), np.asarray(a.obs["state"]))
    assert np.allclose(np.asarray(c.info["rng"]), np.asarray(a.info["rng"]))


def test_eval_script_runs_end_to_end(tmp_path):
    """INC-0056 follow-up: the first re-score crashed in the vmapped reset (lax.cond on MJX data) although the unit
    tests passed. Run the real evaluator on a tiny DEV slice (stand from rest + one moving command)."""
    import json
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[3]
    pol = {"weights": [np.zeros((86, 4)).tolist(), np.zeros((4, 12)).tolist()], "biases": [[0.0] * 4, [0.0] * 12],
           "activation": "swish", "obs_mean": [0.0] * 86, "obs_std": [1.0] * 86}
    (tmp_path / "p.json").write_text(json.dumps(pol))
    r = subprocess.run([sys.executable, str(root / "scripts/rl_eval_stage1.py"), str(tmp_path / "out"), "--dev",
                        "--variant", "v3", "--policy", str(tmp_path / "p.json"), "--profiles", "dev_none",
                        "--commands", "dev_stand,dev_fwd", "--episodes", "1", "--episode-s", "1"],
                       capture_output=True, text=True, timeout=900)
    res = json.loads((tmp_path / "out/result.json").read_text())
    assert res["stand_start"] == "rest" and len(res["episodes"]) == 2, r.stderr[-2000:]


def test_trainer_exports_when_colab_died_after_the_last_checkpoint(tmp_path):
    """Colab v3 run (2026-11-30): a session that dies after its last checkpoint but before the export used to leave no
    export/ and no DONE, and a re-run printed 'already complete' forever. Now the re-run exports the newest checkpoint.
    Tiny CPU run: train -> delete export + DONE (what a disconnect leaves) -> re-run -> exported, DONE written."""
    import json
    import shutil
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[3]
    run = lambda: subprocess.run([sys.executable, str(root / "scripts/rl_train_stage1.py"), "--ckpt-dir",
                                  str(tmp_path / "run"), "--cpu-tiny", "--variant", "v3"],
                                 capture_output=True, text=True, timeout=1200)
    r = run()
    assert (tmp_path / "run/export/policy.json").exists() and (tmp_path / "run/DONE").exists(), r.stderr[-3000:]
    shutil.rmtree(tmp_path / "run/export")
    (tmp_path / "run/DONE").unlink()
    r = run()
    assert "finish_from_checkpoint" in r.stdout and "already complete" not in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
    done = json.loads((tmp_path / "run/DONE").read_text())
    pol = json.loads((tmp_path / "run/export/policy.json").read_text())
    assert done["exported_from"].startswith(str(tmp_path / "run/s000/"))
    assert len(pol["obs_mean"]) == 86 and len(pol["biases"][-1]) == 12
    assert "already complete" in run().stdout                     # a third run changes nothing


def test_trainer_probe_and_early_stop(tmp_path):
    """--probe: one quick-DEV probe per checkpoint (+ step 0) in probe.jsonl, each pointing at a checkpoint that exists;
    --early-stop: the run stops, exports the BEST probed checkpoint and records why (forced here: tiny runs are noise)."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[3]
    run = lambda d, *x, env=None: subprocess.run(
        [sys.executable, str(root / "scripts/rl_train_stage1.py"), "--ckpt-dir", str(tmp_path / d), "--cpu-tiny",
         "--variant", "v3", "--probe", "--probe-episode-s", "0.5", *x], capture_output=True, text=True, timeout=1500,
        env={**os.environ, **(env or {})})
    r = run("a")
    rows = [json.loads(l) for l in (tmp_path / "a/probe.jsonl").read_text().splitlines()]
    assert len(rows) >= 3 and rows[0]["step"] == 0 and rows[0]["ckpt"] is None, r.stderr[-3000:]
    assert all(Path(x["ckpt"]).is_dir() for x in rows[1:]) and {"falls", "wz", "drift", "n_fail"} <= set(rows[1])
    done = json.loads((tmp_path / "a/DONE").read_text())
    assert done["best_probe"]["ckpt"] in [x["ckpt"] for x in rows[1:]]
    r = run("b", "--early-stop", env={"HUMANOID_TEST_FORCE_EARLY_STOP": "1"})
    done = json.loads((tmp_path / "b/DONE").read_text())
    assert done["early_stop"] == "forced by test" and Path(done["exported_from"]).is_dir(), r.stdout[-2000:] + r.stderr[-2000:]
    assert (tmp_path / "b/export/policy.json").exists()


def test_sweep_end_to_end_tiny(tmp_path):
    """rl_sweep_stage1 on CPU with toy sizes: two pilots (probe + early-stop flags on), DEV eval of each, ranking,
    the winner's full run warm-started from its best pilot checkpoint, DEV eval; a re-run changes nothing."""
    import json
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[3]
    # warm start: a tiny v3 run
    r = subprocess.run([sys.executable, str(root / "scripts/rl_train_stage1.py"), "--ckpt-dir", str(tmp_path / "base"),
                        "--cpu-tiny", "--variant", "v3"], capture_output=True, text=True, timeout=1200)
    assert (tmp_path / "base/DONE").exists(), r.stderr[-2000:]
    sweep = lambda: subprocess.run([sys.executable, str(root / "scripts/rl_sweep_stage1.py"), "--root",
                                    str(tmp_path / "sw"), "--variants", "v2,v3", "--init-from", str(tmp_path / "base"),
                                    "--pilot-steps", "3200", "--full-steps", "3200", "--num-envs", "8", "--test-tiny"],
                                   capture_output=True, text=True, timeout=3600)
    r = sweep()
    s = json.loads((tmp_path / "sw/sweep.json").read_text())
    assert s["winner"] in ("v2", "v3") and sorted(s["ranking"]) == ["v2", "v3"], r.stdout[-3000:] + r.stderr[-3000:]
    w = s["winner"]
    for v in ("v2", "v3"):
        assert (tmp_path / f"sw/pilot_{v}/eval_dev/result.json").exists() and (tmp_path / f"sw/pilot_{v}/probe.jsonl").exists()
    full = tmp_path / f"sw/full_{w}"
    assert json.loads((full / "DONE").read_text())["init_from"] == s["pilots"][w]["ckpt"]
    assert (full / "eval_dev/result.json").exists() and s["full"]["variant"] == w
    assert not (tmp_path / f"sw/full_{'v3' if w == 'v2' else 'v2'}").exists()     # only the winner gets the full run
    r2 = sweep()
    assert "$ " not in r2.stdout and json.loads((tmp_path / "sw/sweep.json").read_text())["winner"] == w


# ---------------------------------------------------------------- stage-1 v4 (INC-0057..0060; ladder v4a < v4b < v4c)
@pytest.fixture(scope="module")
def env_v4c():
    from humanoid_rl.train.g1_legs_env import G1LegsJoystick, default_config
    return G1LegsJoystick(config=default_config("v4c"))


def test_v4_ladder_configs():
    """v4a = v3 + feet distance (INC-0057) + unsaturated heading + hard wz tracking (INC-0058); v4b = v4a + squared hip
    cost instead of Playground's L1 (INC-0058); v4c = v4b + 10x yaw-rate-change, real foot-slip, stronger anchor
    (INC-0059 / 0060). Older variants keep every new term at 0. Observation unchanged (v3 -> v4 warm start)."""
    from humanoid_rl.train.g1_legs_env import default_config
    from humanoid_rl.train.variants import VARIANTS
    assert {"v4a", "v4b", "v4c"} <= set(VARIANTS)
    c3, a, b, c = (default_config(v) for v in ("v3", "v4a", "v4b", "v4c"))
    new = ("feet_distance", "tracking_ang_vel_hard", "hip_pos_sq", "foot_contact_vel")
    for old in ("v1", "v2", "v3"):
        assert all(default_config(old).reward_config.scales[k] == 0.0 for k in new)
    for k in ("pure_turn_prob", "long_hold_prob", "anchor_clip_m"):
        assert a.v3[k] == c3.v3[k]                                         # v4 keeps v3's command / hold changes
    sa, sb, sc, s3 = (x.reward_config.scales for x in (a, b, c, c3))
    assert sa["feet_distance"] < 0 and sa["tracking_ang_vel_hard"] > 0 and a.v3["heading_sigma"] > c3.v3["heading_sigma"]
    assert sa["joint_deviation_hip"] == s3["joint_deviation_hip"] and sa["hip_pos_sq"] == 0.0
    assert sb["joint_deviation_hip"] == 0.0 and sb["hip_pos_sq"] < 0                      # L1 -> squared
    assert all(sb[k] == sa[k] for k in ("feet_distance", "tracking_ang_vel_hard")) and b.v3["heading_sigma"] == a.v3["heading_sigma"]
    assert sc["yaw_rate_change"] == 10 * s3["yaw_rate_change"] and sc["foot_contact_vel"] < 0
    assert sc["stand_anchor"] < s3["stand_anchor"] and sc["hip_pos_sq"] == sb["hip_pos_sq"]


def test_v4_reward_terms(env_v4c):
    """The new terms compute what the plan says (values checked against hand formulas on a real state)."""
    import jax.numpy as jnp
    e = env_v4c
    reset, step = jax.jit(e.reset), jax.jit(e.step)
    st = step(reset(jax.random.PRNGKey(6)), jnp.zeros(12))
    R = lambda data, info, contact=jnp.ones(2, bool): e._get_reward(data, jnp.zeros(12), info, st.metrics, jnp.zeros(()),
                                                                     jnp.zeros(2, bool), contact)
    cfg = e._config.v4
    # feet distance: 0 at the normal stance, max(0, min_dist - d) when the feet come close
    feet = np.asarray(st.data.site_xpos[e._feet_site_id])
    d = float(np.linalg.norm(feet[0, :2] - feet[1, :2]))
    r = R(st.data, st.info)
    assert abs(float(r["feet_distance"]) - max(0.0, cfg["feet_min_dist"] - d)) < 1e-5
    # hard wz tracking: exp(-k |e|) - lin |e| with e = cmd_wz - gyro_z
    info = dict(st.info)
    info["command"] = jnp.array([0.0, 0.0, 0.4])
    r = R(st.data, info)
    err = abs(0.4 - float(e.get_gyro(st.data, "pelvis")[2]))
    assert abs(float(r["tracking_ang_vel_hard"]) - (np.exp(-cfg["ang_hard_k"] * err) - cfg["ang_hard_lin"] * err)) < 1e-4
    # squared hip roll / yaw deviation (Playground's hip indices)
    q = np.asarray(st.data.qpos[7:])
    dev = q[np.asarray(e._hip_indices)] - np.asarray(e._default_pose)[np.asarray(e._hip_indices)]
    assert abs(float(r["hip_pos_sq"]) - float(np.sum(dev ** 2))) < 1e-5
    # foot velocity while in contact: sum of squared foot linear velocity, only for feet in contact
    fv = np.asarray(st.data.sensordata[e._foot_linvel_sensor_adr]).reshape(2, 3)
    r1 = R(st.data, st.info, jnp.array([True, False]))
    assert abs(float(r1["foot_contact_vel"]) - float(np.sum(fv[0] ** 2))) < 1e-5
    assert float(R(st.data, st.info, jnp.zeros(2, bool))["foot_contact_vel"]) == 0.0


def test_v4c_runs_inside_the_brax_training_wrapper(env_v4c):
    import jax.numpy as jnp
    from mujoco_playground import registry, wrapper
    rand = registry.get_domain_randomizer("G1JoystickFlatTerrain")
    w = wrapper.wrap_for_brax_training(env_v4c, episode_length=20, action_repeat=1,
                                       randomization_fn=lambda m: rand(m, jax.random.split(jax.random.PRNGKey(0), 4)))
    st = jax.jit(w.reset)(jax.random.split(jax.random.PRNGKey(1), 4))
    step = jax.jit(w.step)
    for _ in range(25):                                   # crosses one autoreset (episode_length 20)
        st = step(st, jnp.zeros((4, 12)))
    for k in ("feet_distance", "tracking_ang_vel_hard", "hip_pos_sq", "foot_contact_vel"):
        assert np.all(np.isfinite(np.asarray(st.metrics[f"reward/{k}"])))
    assert np.all(np.isfinite(np.asarray(st.reward)))


def test_diag_solver_iterations_reach_the_mjx_model():
    """rl_diag_stage1 --solver-iterations (P1): the MJX model the env steps with gets N; None keeps the XML's 3."""
    import importlib.util
    from pathlib import Path
    from humanoid_rl.train.g1_legs_env import G1LegsJoystick, default_config
    spec = importlib.util.spec_from_file_location("diag", Path(__file__).resolve().parents[3] / "scripts/rl_diag_stage1.py")
    d = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(d)
    e = G1LegsJoystick(config=default_config("v4a"))
    assert e.mjx_model.opt.iterations == 3
    d.set_solver_iterations(e, None)
    assert e.mjx_model.opt.iterations == 3
    d.set_solver_iterations(e, 10)
    assert e._mj_model.opt.iterations == 10 and e.mjx_model.opt.iterations == 10
