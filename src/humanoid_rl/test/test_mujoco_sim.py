"""Gazebo integration version A: the MuJoCo sim node (tests committed 2026-12-02 BEFORE the code; flag rl_stage2_live,
default off). MuJoCo (CPU) runs the physics of the STOCK G1 with the TRAINING env's own model (exported from G1TrackEnv
v4a after its edits, incl. wrist kp 20, INC-0047); Gazebo only displays.

Spec humanoid_rl.runtime.frames (pure numpy):
  gravity_body(w, x, y, z) -> world gravity [0, 0, -1] in the body frame of quaternion (w, x, y, z)
  quat_from_mat(R) -> (w, x, y, z), w >= 0
Spec humanoid_rl.runtime.mujoco_sim (mujoco CPU, no rclpy / jax):
  MujocoSim(model, ctrl_dt=0.02, keyframe="knees_bent", imu_site="imu_in_pelvis", root_body="pelvis")
    ValueError unless: model.opt.timestep divides ctrl_dt (n_substeps = round(ctrl_dt / timestep)), one position
      actuator per hinge joint, actuator i drives the joint at qpos[7 + i] (the env's motor_targets order)
    reset() -> keyframe qpos, zero qvel, ctrl = keyframe qpos[7:] (as the env's reset)
    step(targets) -> ctrl = targets, then n_substeps mj_step (the env's mjx_env.step); ValueError for a wrong shape or a
      non-finite value, and then ctrl / state stay unchanged
    state() -> SimState(q, qd, linvel, gyro, gravity, quat, pelvis_z, t): q / qd = qpos[7:] / qvel[6:]; linvel / gyro =
      sensors "local_linvel_pelvis" / "gyro_pelvis" (the env's get_local_linvel / get_gyro); gravity = imu site xmat.T @
      [0, 0, -1] (the env's gravity); quat = the imu site's world orientation, so gravity_body(*quat) == gravity
  actuator_kp(model, joint) -> the position gain of the actuator on that joint
  MujocoSim.from_mjb(path, **kw) loads a model saved by scripts/gen_live_sim_model.py
Spec humanoid_rl.live.mujoco_sim_node (ROS): flag rl_stage2_live; subscribes ONLY to RL_ACTUATOR for commands (the
  safety node's output: the policy can never drive the sim directly) and publishes ONLY RL_SIM_JOINTS / RL_SIM_IMU /
  RL_SIM_ODOM. stage2_policy_node uses runtime.frames.gravity_body (one definition on both sides).
Gated (HUMANOID_LOCK_TESTS=1, steps the JAX env: under the lock, CPU, nice 19): the exported model has wrist kp 20 and the
  env's timestep / n_substeps; CPU MuJoCo vs the training backend (MJX impl of the config), same motor targets from the
  keyframe for 50 control steps (1 s; standing + a small leg sine): max |dq| <= 0.05 rad and |dz pelvis| <= 0.01 m
  (tolerances fixed here before the first run).
"""
from __future__ import annotations

import ast
import os
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
ROOT = Path(__file__).resolve().parents[3]
LIVE = ROOT / "src/humanoid_rl/humanoid_rl/live"

TINY = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <geom type="plane" size="5 5 0.1"/>
    <body name="pelvis" pos="0 0 0.8">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1" mass="5"/>
      <site name="imu_in_pelvis"/>
      <body name="thigh" pos="0 0 -0.2">
        <joint name="a_joint" type="hinge" axis="0 1 0" range="-1 1"/>
        <geom type="capsule" size="0.03 0.1" mass="1"/>
        <body name="shin" pos="0 0 -0.2">
          <joint name="b_joint" type="hinge" axis="0 1 0" range="-1 1"/>
          <geom type="capsule" size="0.03 0.1" mass="1"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a" joint="a_joint" kp="40"/>
    <position name="b" joint="b_joint" kp="20"/>
  </actuator>
  <sensor>
    <velocimeter name="local_linvel_pelvis" site="imu_in_pelvis"/>
    <gyro name="gyro_pelvis" site="imu_in_pelvis"/>
  </sensor>
  <keyframe><key name="knees_bent" qpos="0 0 0.8 1 0 0 0 0.2 -0.3"/></keyframe>
</mujoco>
"""


def tiny(**kw):
    from humanoid_rl.runtime.mujoco_sim import MujocoSim
    return MujocoSim(mujoco.MjModel.from_xml_string(TINY), **kw)


def test_gravity_body_and_quat():
    from humanoid_rl.runtime.frames import gravity_body, quat_from_mat
    assert np.allclose(gravity_body(1, 0, 0, 0), [0, 0, -1])
    th = 0.4                                                     # pitched forward about y
    R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    q = quat_from_mat(R)
    assert q[0] >= 0 and np.isclose(np.linalg.norm(q), 1)
    assert np.allclose(gravity_body(*q), R.T @ [0, 0, -1])


def test_reset_step_state():
    s = tiny()
    assert s.n_substeps == 10
    s.reset()
    st = s.state()
    assert np.allclose(st.q, [0.2, -0.3]) and np.allclose(st.qd, 0) and np.allclose(s.data.ctrl, [0.2, -0.3])
    assert np.allclose(st.gravity, [0, 0, -1]) and st.pelvis_z == pytest.approx(0.8)
    t0 = st.t
    s.step(np.array([0.5, -0.5]))
    st = s.state()
    assert st.t == pytest.approx(t0 + 0.02) and np.allclose(s.data.ctrl, [0.5, -0.5])
    for f in ("linvel", "gyro", "gravity"):
        assert getattr(st, f).shape == (3,)
    from humanoid_rl.runtime.frames import gravity_body
    assert np.allclose(gravity_body(*st.quat), st.gravity, atol=1e-9)


def test_bad_targets_change_nothing():
    s = tiny()
    s.reset()
    s.step(np.array([0.1, 0.1]))
    q, t, c = s.data.qpos.copy(), s.data.time, s.data.ctrl.copy()
    for bad in (np.array([0.1]), np.array([np.nan, 0.0]), np.array([0.0, np.inf])):
        with pytest.raises(ValueError):
            s.step(bad)
        assert np.array_equal(s.data.qpos, q) and s.data.time == t and np.array_equal(s.data.ctrl, c)


def test_model_checks():
    from humanoid_rl.runtime.mujoco_sim import MujocoSim, actuator_kp
    m = mujoco.MjModel.from_xml_string(TINY)
    assert actuator_kp(m, "a_joint") == 40 and actuator_kp(m, "b_joint") == 20
    with pytest.raises(ValueError):
        MujocoSim(m, ctrl_dt=0.015)                                # not a multiple of the timestep
    swapped = TINY.replace('<position name="a" joint="a_joint" kp="40"/>\n    <position name="b" joint="b_joint" kp="20"/>',
                           '<position name="b" joint="b_joint" kp="20"/>\n    <position name="a" joint="a_joint" kp="40"/>')
    with pytest.raises(ValueError):
        MujocoSim(mujoco.MjModel.from_xml_string(swapped))         # actuator order != qpos order


def test_mjb_roundtrip(tmp_path):
    from humanoid_rl.runtime.mujoco_sim import MujocoSim, actuator_kp
    m = mujoco.MjModel.from_xml_string(TINY)
    m.actuator_gainprm[1, 0], m.actuator_biasprm[1, 1] = 33.0, -33.0   # an edit after compile survives the MJB
    p = tmp_path / "m.mjb"
    mujoco.mj_saveModel(m, str(p), None)
    s = MujocoSim.from_mjb(p)
    assert actuator_kp(s.model, "b_joint") == 33.0


# ------------------------------------------------------------------ ROS wiring (static: no rclpy on the host)
def _calls(path, attr):
    out = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == attr and len(node.args) >= 2:
            t = node.args[1]
            out.append(t.value if isinstance(t, ast.Constant) else ast.unparse(t))
    return out


def test_sim_node_listens_only_to_the_safety_node():
    p = LIVE / "mujoco_sim_node.py"
    assert sorted(_calls(p, "create_publisher")) == sorted(["T.RL_SIM_JOINTS", "T.RL_SIM_IMU", "T.RL_SIM_ODOM"])
    subs = _calls(p, "create_subscription")
    assert "T.RL_ACTUATOR" in subs and "T.RL_TARGET" not in subs
    src = p.read_text()
    assert "RL_TARGET" not in src and "/humanoid/rl/target" not in src and "joint_trajectory" not in src
    assert 'enabled("rl_stage2_live")' in src


def test_policy_node_uses_shared_gravity():
    src = (LIVE / "stage2_policy_node.py").read_text()
    assert "from humanoid_rl.runtime.frames import gravity_body" in src and "def gravity_body" not in src


def test_setup_entry_point():
    assert "mujoco_sim_node = humanoid_rl.live.mujoco_sim_node:main" in (ROOT / "src/humanoid_rl/setup.py").read_text()


# ------------------------------------------------------------------ gated: against the training backend
@pytest.mark.skipif(os.environ.get("HUMANOID_LOCK_TESTS") != "1",
                    reason="steps the JAX env: run under the GPU lock (HUMANOID_LOCK_TESTS=1, CPU, nice 19)")
def test_cpu_sim_matches_training_backend(tmp_path):
    jax = pytest.importorskip("jax")
    pytest.importorskip("mujoco_playground")
    from mujoco_playground._src import mjx_env
    from humanoid_rl.runtime.mujoco_sim import MujocoSim, actuator_kp
    from humanoid_rl.stage2.reference import MotionBank
    from humanoid_rl.train.g1_track_env import G1TrackEnv, default_config
    z = lambda *s: np.zeros(s, np.float32)  # noqa: E731
    bank = MotionBank(joints=z(1, 2, 29), root_vel=z(1, 2, 3), height=z(1, 2), yaw_rate=z(1, 2), keypoints=z(1, 2, 8, 3),
                      length=np.full(1, 2, np.int32), level=np.ones(1, np.int32), category=np.zeros(1, np.int32),
                      ids=np.array(["x#0"]), dt=0.02, split="train")
    cfg = default_config("v4a")
    env = G1TrackEnv(bank=bank, config=cfg, eval_mode=True)
    p = tmp_path / "g1.mjb"
    mujoco.mj_saveModel(env.mj_model, str(p), None)
    sim = MujocoSim.from_mjb(p, ctrl_dt=cfg.ctrl_dt)
    assert sim.n_substeps == env.n_substeps
    for side in ("left", "right"):
        for j in ("roll", "pitch", "yaw"):
            assert actuator_kp(sim.model, f"{side}_wrist_{j}_joint") == 20.0
    sim.reset()
    q0 = np.asarray(env.mj_model.keyframe("knees_bent").qpos)
    d = mjx_env.make_data(env.mj_model, qpos=jax.numpy.asarray(q0), qvel=jax.numpy.zeros(env.mj_model.nv),
                          ctrl=jax.numpy.asarray(q0[7:]), impl=env.mjx_model.impl.value, naconmax=cfg.naconmax,
                          njmax=cfg.njmax)
    step = jax.jit(lambda dd, u: mjx_env.step(env.mjx_model, dd, u, env.n_substeps))
    dflt = q0[7:]
    for k in range(50):
        u = dflt.copy()
        u[:12] += 0.1 * np.sin(2 * np.pi * k * cfg.ctrl_dt) * (k >= 25)
        d = step(d, jax.numpy.asarray(u, jax.numpy.float32))
        sim.step(u)
        dq = np.max(np.abs(np.asarray(d.qpos[7:]) - sim.data.qpos[7:]))
        dz = abs(float(d.qpos[2]) - sim.data.qpos[2])
        assert dq <= 0.05 and dz <= 0.01, f"step {k}: dq {dq:.4f} dz {dz:.4f}"
