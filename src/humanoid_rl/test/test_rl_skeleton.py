"""Held-out tests (committed before the code): RL phase 2 PREP skeleton (flag rl_balance_policy). CPU only.

Spec:
  * scripts/gen_mjcf.py generates src/humanoid_description/mjcf/g1_plus.xml from the upstream G1+ URDF (never hand-edit):
    floating base (freejoint on pelvis), floor, gravity ON (0, 0, -9.81), one position actuator per revolute joint
    (31), joint ranges = URDF limits tightened by src/humanoid_safety/config/safety.yaml (joint_limit_overrides +
    legs.joint_limit_overrides), actuator ctrlrange = the joint range, timestep 0.002 s.
    humanoid_rl.mjcf.expected_limits() -> {joint: (lo, hi)} (the effective limits), humanoid_rl.mjcf.build_xml() -> str
    (the file is in sync with it).
  * humanoid_rl.env.G1Env(cfg=EnvConfig()): reset(seed) -> obs (np.float32, shape (obs_dim,)); step(action in
    [-1, 1]^12, the LEG joints only - design change 2026-11-29) -> (obs, reward, done, info); leg target = stand pose +
    action_scale * action, clipped to the limits; the 19 upper-body joints follow the disturbance generator;
    control 50 Hz (10 physics steps); info["reward_terms"] (dict of floats), info["fallen"]; done when fallen or at
    episode end; command (vx, vy, wz) part of the obs.
  * humanoid_rl.mocap.bvh: parse(text) -> Skeleton (joint names, parents, offsets, channels, frames, frame_time);
    fk(skel) -> (T, J, 3) global joint positions (BVH units, BVH axes).
  * humanoid_rl.mocap.retarget_clip.bvh_to_clip(skel, cfg) -> humanoid_common Clip of G1+ joints + base channels,
    using our retargeting code (retarget/legs.py, retargeter.py); every joint inside the effective limits.
  * humanoid_rl.runtime.mlp: pure-Python (no numpy import) MLP forward from exported weights; equals a numpy reference.
  * No mocap data (or anything derived from LAFAN1) is tracked by git.
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
MJCF = ROOT / "src/humanoid_description/mjcf/g1_plus.xml"
MESHES = ROOT / "src/humanoid_description/meshes"
mujoco = pytest.importorskip("mujoco")
needs_meshes = pytest.mark.skipif(not any(MESHES.glob("*.STL")), reason="meshes not fetched (scripts/fetch_meshes.sh)")


# ---------------------------------------------------------------- MJCF
def test_mjcf_in_sync_with_generator():
    from humanoid_rl.mjcf import build_xml
    assert MJCF.exists(), "run scripts/gen_mjcf.py"
    assert MJCF.read_text() == build_xml(), "generated MJCF is stale: run scripts/gen_mjcf.py (never hand-edit)"


@needs_meshes
def test_mjcf_loads_with_gravity_floor_actuators_and_limits():
    from humanoid_rl.mjcf import expected_limits
    m = mujoco.MjModel.from_xml_path(str(MJCF))
    assert m.nu == 31 and m.nq == 7 + 31 and m.nv == 6 + 31
    assert m.opt.gravity[2] == pytest.approx(-9.81) and m.opt.timestep == pytest.approx(0.002)
    assert m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert any(m.geom(i).type == mujoco.mjtGeom.mjGEOM_PLANE for i in range(m.ngeom))
    lim = expected_limits()
    assert len(lim) == 31
    for name, (lo, hi) in lim.items():
        j = m.joint(name)
        assert j.range[0] == pytest.approx(lo, abs=1e-6) and j.range[1] == pytest.approx(hi, abs=1e-6), name
        a = m.actuator(name)
        assert a.ctrlrange[0] == pytest.approx(lo, abs=1e-6) and a.ctrlrange[1] == pytest.approx(hi, abs=1e-6), name


def test_expected_limits_tighten_with_safety_yaml():
    from humanoid_rl.mjcf import expected_limits
    lim = expected_limits()
    assert lim["left_elbow_joint"][1] == pytest.approx(np.pi / 2)          # safety.yaml: no hyperextension
    assert lim["waist_yaw_joint"] == pytest.approx((-0.8, 0.8))
    assert lim["left_hip_pitch_joint"] == pytest.approx((-2.0, 0.8))      # legs.joint_limit_overrides


@needs_meshes
def test_gravity_is_on_unactuated_robot_falls():
    m = mujoco.MjModel.from_xml_path(str(MJCF))
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    z0 = d.qpos[2]
    m.actuator_gainprm[:, 0] = 0.0      # no actuation
    m.actuator_biasprm[:, :] = 0.0
    for _ in range(1500):               # 3 s
        mujoco.mj_step(m, d)
    assert d.qpos[2] < z0 - 0.2


# ---------------------------------------------------------------- env
@needs_meshes
def test_random_policy_rollout_runs_on_cpu():
    from humanoid_rl.env import EnvConfig, G1Env
    env = G1Env(EnvConfig(episode_s=4.0))
    obs = env.reset(seed=0)
    assert obs.dtype == np.float32 and obs.shape == (env.obs_dim,)
    rng = np.random.default_rng(0)
    steps, done = 0, False
    while not done and steps < 200:
        obs, rew, done, info = env.step(rng.uniform(-1, 1, 12))
        assert np.all(np.isfinite(obs)) and np.isfinite(rew)
        assert set(info["reward_terms"]) >= {"lin_vel_tracking", "ang_vel_tracking", "alive"}
        steps += 1
    assert steps >= 10


@needs_meshes
def test_targets_clipped_to_limits():
    from humanoid_rl.env import EnvConfig, G1Env
    from humanoid_rl.mjcf import expected_limits
    env = G1Env(EnvConfig())
    env.reset(seed=1)
    env.step(np.full(12, 1.0))
    lim = expected_limits()
    for name, q in env.last_targets.items():
        assert lim[name][0] - 1e-9 <= q <= lim[name][1] + 1e-9


# ---------------------------------------------------------------- mocap
BVH = """HIERARCHY
ROOT Hips
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Spine
  {
    OFFSET 0 10 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
      OFFSET 0 5 0
    }
  }
}
MOTION
Frames: 2
Frame Time: 0.0333333
0 90 0 0 0 0 0 0 0
1 90 0 90 0 0 0 0 0
"""


def test_bvh_parse_and_fk():
    from humanoid_rl.mocap.bvh import fk, parse
    s = parse(BVH)
    assert s.names[:2] == ["Hips", "Spine"] and s.frames.shape == (2, 9) and s.frame_time == pytest.approx(1 / 30, rel=1e-3)
    P = fk(s)
    assert P[0, 0] == pytest.approx([0, 90, 0]) and P[0, 1] == pytest.approx([0, 100, 0])
    assert P[1, 0] == pytest.approx([1, 90, 0])
    assert P[1, 1] == pytest.approx([1 - 10, 90, 0], abs=1e-6)     # Spine rotated 90 deg about Z at the root: +y -> -x


def test_retarget_standing_skeleton_to_g1_clip():
    from humanoid_rl.mjcf import expected_limits
    from humanoid_rl.mocap.retarget_clip import bvh_to_clip, standing_test_skeleton
    clip = bvh_to_clip(standing_test_skeleton(frames=10))
    lim = expected_limits()
    assert clip.positions.shape[0] == 10
    for k, n in enumerate(clip.joint_names):
        if n in lim:
            assert np.all(clip.positions[:, k] >= lim[n][0] - 1e-9) and np.all(clip.positions[:, k] <= lim[n][1] + 1e-9), n
    q = dict(zip(clip.joint_names, clip.positions[0]))
    assert abs(q["left_knee_joint"]) < 0.15 and abs(q["right_knee_joint"]) < 0.15       # straight legs
    assert {"base_x", "base_y", "base_z", "base_yaw"} <= set(clip.joint_names)


# ---------------------------------------------------------------- runtime
def test_runtime_mlp_numpy_free_and_matches_reference():
    from humanoid_rl.runtime import mlp
    src = Path(mlp.__file__).read_text()
    imported = {a.name.split(".")[0] for n in ast.walk(ast.parse(src)) if isinstance(n, (ast.Import, ast.ImportFrom))
                for a in (n.names if isinstance(n, ast.Import) else [ast.alias(n.module or "")])}
    assert "numpy" not in imported and "torch" not in imported and "jax" not in imported
    rng = np.random.default_rng(0)
    sizes = [12, 16, 8, 4]
    W = [rng.normal(size=(a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
    B = [rng.normal(size=b) for b in sizes[1:]]
    net = mlp.MLP([w.tolist() for w in W], [b.tolist() for b in B], activation="elu")
    x = rng.normal(size=12)
    h = x
    for i, (w, b) in enumerate(zip(W, B)):
        h = h @ w + b
        if i < len(W) - 1:
            h = np.where(h > 0, h, np.expm1(h))
    assert np.allclose(net(x.tolist()), h, atol=1e-9)


# ---------------------------------------------------------------- licences
def test_no_mocap_data_committed():
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    bad = [f for f in files if f.lower().endswith((".bvh", ".c3d", ".fbx", ".amc", ".asf", ".npz"))
           or "lafan" in f.lower() and not f.endswith((".md", ".py", ".yaml", ".sh", ".ipynb"))]
    assert bad == []
