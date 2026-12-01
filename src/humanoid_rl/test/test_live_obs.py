"""Gazebo integration version A (docs/gazebo_policy_plan.md L1 step 1; tests committed 2026-12-01 BEFORE the code):
the LIVE observation, built from webcam -> MediaPipe -> retarget (G1+ joint angles + the foot-lock base estimate) and the
MEASURED robot state, must have exactly the training env's layout (G1TrackEnv = Playground G1 joystick state + the
stage-2 reference features).

Spec humanoid_rl.runtime.obs_layout (pure Python):
  STOCK_G1_JOINTS: the 29 Playground joints in actuator order = disturbance.LEGS + waist (3) + left arm (7) + right arm (7)
  NECK_JOINTS = ("neck_yaw_joint", "neck_pitch_joint"): G1+ only, never in the policy (moved kinematically)
  STAGE1 / STAGE2: ((name, size), ...); size(layout); slices(layout) -> {name: slice}
    STAGE1 = linvel 3, gyro 3, gravity 3, command 3, joint_pos 29 (q - default), joint_vel 29, last_leg_act 12,
             phase 4 ([cos l, cos r, sin l, sin r])                                                  -> 86
    STAGE2 = STAGE1 + ref_frames 87 (frames t, t-1, t-2 minus default, flattened), ref_root_vel 3, ref_height 1,
             ref_yaw_rate 1, last_upper 17                                                          -> 195
Spec humanoid_rl.runtime.live_obs (numpy):
  RobotState(q, qd, linvel, gyro, gravity): measured, STOCK_G1_JOINTS order, body-frame vectors
  RefFrame(q, root_vel, height, yaw_rate): one reference frame (STOCK order, body-frame root velocity)
  PhaseClock(dt=0.02, gait_freq=1.375, freeze_at_zero_cmd=True): phase starts [0, pi]; obs() is the phase BEFORE this
    step's update (Playground builds the obs before advancing it); advance(command) wraps phase + 2 pi dt f to (-pi, pi],
    then (v2+ variants, incl. v4a) sets [pi, pi] when |command| < 0.01
  LiveObsBuilder(default_pose, dt=0.02, ramp_s=RAMP_S): push(RefFrame) each tick (history of 3, causal, clamped like
    reference.causal_indices at the start); build(state, last_leg_act, last_upper) -> (195,) and advances the clock.
    Ramp: command uses r(ep_t) of the frame BEFORE the push, the features r(ep_t + dt) (the env advances ep_t between
    the two); stop -> push(stand_frame(default_pose)).
Spec humanoid_rl.runtime.live_reference (numpy):
  split_g1plus(joints: {name: rad}, default_pose, lo, hi) -> (q29 STOCK order clipped to [lo, hi], missing -> default,
    neck {name: rad}); body_velocity(xy0, xy1, yaw0, yaw1, z0, z1, z_first, dt) -> (root_vel (3,), height, yaw_rate),
    the bank's convention (bank_build.root_signals): world xy velocity rotated into the body frame of yaw1, vz = dz/dt,
    height = z1 - z_first (relative to the session's first frame), yaw rate from the wrapped yaw difference.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

D = np.linspace(-0.3, 0.3, 29)                       # a recognisable default pose


def _layout():
    from humanoid_rl.runtime import obs_layout as L
    return L


def test_layout_sizes_and_order():
    L = _layout()
    from humanoid_rl.stage2.reference import N_REF_FEATURES
    assert L.size(L.STAGE1) == 86 and L.size(L.STAGE2) == 195
    assert L.size(L.STAGE2) == L.size(L.STAGE1) + N_REF_FEATURES + 17          # = 86 + g1_track_env.N_NEW_OBS
    assert [n for n, _ in L.STAGE1] == ["linvel", "gyro", "gravity", "command", "joint_pos", "joint_vel",
                                        "last_leg_act", "phase"]
    assert [n for n, _ in L.STAGE2][8:] == ["ref_frames", "ref_root_vel", "ref_height", "ref_yaw_rate", "last_upper"]
    s = L.slices(L.STAGE2)
    assert s["joint_pos"] == slice(12, 41) and s["last_leg_act"] == slice(70, 82) and s["ref_frames"] == slice(86, 173)
    assert s["last_upper"] == slice(178, 195)


def test_stock_joint_order_and_neck():
    L = _layout()
    from humanoid_rl import disturbance as dist
    j = L.STOCK_G1_JOINTS
    assert len(j) == 29 and list(j[:12]) == dist.LEGS and list(j[12:]) == dist.UPPER_BODY[:17]
    assert L.NECK_JOINTS == ("neck_yaw_joint", "neck_pitch_joint") and not set(L.NECK_JOINTS) & set(j)


def _state(**kw):
    from humanoid_rl.runtime.live_obs import RobotState
    base = dict(q=D + 0.01, qd=np.full(29, 0.2), linvel=np.array([0.1, 0.2, 0.3]), gyro=np.array([0.4, 0.5, 0.6]),
                gravity=np.array([0.0, 0.0, -1.0]))
    base.update(kw)
    return RobotState(**base)


def test_segments_land_in_their_slots():
    L = _layout()
    from humanoid_rl.runtime.live_obs import LiveObsBuilder, RefFrame
    b = LiveObsBuilder(D, ramp_s=0.02)                      # ramp done after one tick: r(prev)=0, r(next)=1
    q1 = D + np.arange(29) * 0.001
    b.push(RefFrame(q=q1, root_vel=np.array([0.3, -0.1, 0.0]), height=-0.05, yaw_rate=0.2))
    leg, up = np.linspace(-1, 1, 12), np.linspace(-0.5, 0.5, 17)
    o = b.build(_state(), leg, up)
    s = L.slices(L.STAGE2)
    assert o.shape == (195,)
    assert np.allclose(o[s["linvel"]], [0.1, 0.2, 0.3]) and np.allclose(o[s["gyro"]], [0.4, 0.5, 0.6])
    assert np.allclose(o[s["gravity"]], [0, 0, -1])
    assert np.allclose(o[s["joint_pos"]], 0.01) and np.allclose(o[s["joint_vel"]], 0.2)
    assert np.allclose(o[s["last_leg_act"]], leg) and np.allclose(o[s["last_upper"]], up)
    assert np.allclose(o[s["phase"]], [1.0, -1.0, 0.0, 0.0], atol=1e-7)        # [cos 0, cos pi, sin 0, sin pi]
    assert np.allclose(o[s["command"]], 0.0)                                   # r(ep_t = 0) = 0
    fr = o[s["ref_frames"]].reshape(3, 29)
    assert np.allclose(fr, q1 - D)                                             # t, t-1, t-2 clamped to the only frame
    assert np.allclose(o[s["ref_root_vel"]], [0.3, -0.1, 0.0]) and np.isclose(o[s["ref_height"]][0], -0.05)
    assert np.isclose(o[s["ref_yaw_rate"]][0], 0.2)
    b.push(RefFrame(q=q1 + 0.1, root_vel=np.array([0.5, 0.0, 0.0]), height=0.0, yaw_rate=0.0))
    o2 = b.build(_state(), leg, up)
    assert np.allclose(o2[s["command"]], [0.3, -0.1, 0.2])                    # ramp complete: the frame BEFORE the push
    fr2 = o2[s["ref_frames"]].reshape(3, 29)
    assert np.allclose(fr2[0], q1 + 0.1 - D) and np.allclose(fr2[1], q1 - D) and np.allclose(fr2[2], q1 - D)


def test_ramp_blends_from_default():
    from humanoid_rl.runtime.live_obs import LiveObsBuilder, RefFrame
    L = _layout()
    s = L.slices(L.STAGE2)
    b = LiveObsBuilder(D, ramp_s=0.04)                      # r(next) after the first tick = 0.02 / 0.04 = 0.5
    b.push(RefFrame(q=D + 0.2, root_vel=np.array([0.4, 0, 0]), height=0.0, yaw_rate=0.0))
    o = b.build(_state(), np.zeros(12), np.zeros(17))
    assert np.allclose(o[s["ref_frames"]].reshape(3, 29)[0], 0.1) and np.allclose(o[s["ref_root_vel"]], [0.2, 0, 0])


def test_phase_clock_matches_playground_order():
    from humanoid_rl.runtime.live_obs import PhaseClock
    c = PhaseClock(dt=0.02, gait_freq=1.375)
    assert np.allclose(c.phase, [0.0, np.pi])
    c.advance(np.array([0.5, 0.0, 0.0]))
    d = 2 * np.pi * 0.02 * 1.375
    assert np.allclose(c.phase, [d, -np.pi + d])                               # pi + d wraps to -pi + d
    c.advance(np.zeros(3))
    assert np.allclose(c.phase, [np.pi, np.pi])                                # standing command: frozen (v2+)
    assert np.allclose(c.obs(), [-1, -1, 0, 0], atol=1e-7)


def test_stop_frame_is_the_stand():
    from humanoid_rl.runtime.live_obs import stand_frame
    f = stand_frame(D)
    assert np.allclose(f.q, D) and np.allclose(f.root_vel, 0) and f.height == 0.0 and f.yaw_rate == 0.0


def test_split_g1plus_drops_neck_and_clips():
    L = _layout()
    from humanoid_rl.runtime.live_reference import split_g1plus
    lo, hi = np.full(29, -0.25), np.full(29, 0.25)
    joints = {n: 0.1 for n in L.STOCK_G1_JOINTS}
    joints["left_knee_joint"] = 2.0                         # out of range -> clipped
    del joints["right_elbow_joint"]                         # missing -> default
    joints.update(neck_yaw_joint=0.3, neck_pitch_joint=-0.2)
    q, neck = split_g1plus(joints, D, lo, hi)
    j = list(L.STOCK_G1_JOINTS)
    assert q.shape == (29,) and q[j.index("left_knee_joint")] == 0.25
    assert q[j.index("right_elbow_joint")] == pytest.approx(np.clip(D[j.index("right_elbow_joint")], -0.25, 0.25))
    assert neck == {"neck_yaw_joint": 0.3, "neck_pitch_joint": -0.2}


def test_body_velocity_from_base_estimate():
    from humanoid_rl.runtime.live_reference import body_velocity
    # world +x at 0.5 m/s while facing +y (yaw pi/2): body frame (0, -0.5)
    v, h, wz = body_velocity(np.array([0.0, 0.0]), np.array([0.01, 0.0]), np.pi / 2, np.pi / 2, 0.80, 0.78, 0.82, 0.02)
    assert np.allclose(v[:2], [0.0, -0.5], atol=1e-9) and v[2] == pytest.approx(-1.0)          # (0.78 - 0.80) / 0.02
    assert h == pytest.approx(-0.04) and wz == 0.0                             # height relative to the first frame
    _, _, wz = body_velocity(np.zeros(2), np.zeros(2), np.pi - 0.01, -np.pi + 0.01, 0.8, 0.8, 0.8, 0.02)
    assert wz == pytest.approx(1.0)                                            # wrapped: +0.02 rad in 0.02 s


@pytest.mark.skipif(os.environ.get("HUMANOID_LOCK_TESTS") != "1",
                    reason="steps the JAX env: run under the GPU lock (HUMANOID_LOCK_TESTS=1, CPU, nice 19)")
def test_parity_with_training_env():
    """Recorded G1TrackEnv states (eval mode, noise 0) -> LiveObsBuilder gives the env's own observation (1e-5)."""
    jax = pytest.importorskip("jax")
    pytest.importorskip("mujoco_playground")
    from humanoid_rl.runtime.live_obs import LiveObsBuilder, RefFrame, RobotState
    from humanoid_rl.stage2.reference import MotionBank
    from humanoid_rl.train.g1_track_env import G1TrackEnv, default_config
    K, T = 1, 40
    rng = np.random.default_rng(0)
    cfg = default_config("v4a")
    cfg.noise_config.level = 0.0
    env0 = G1TrackEnv(bank=MotionBank(joints=np.zeros((K, T, 29), np.float32), root_vel=np.zeros((K, T, 3), np.float32),
                                      height=np.zeros((K, T), np.float32), yaw_rate=np.zeros((K, T), np.float32),
                                      keypoints=np.zeros((K, T, 8, 3), np.float32), length=np.full(K, T, np.int32),
                                      level=np.ones(K, np.int32), category=np.zeros(K, np.int32), ids=np.array(["a#0"]),
                                      dt=0.02, split="train"), config=cfg, eval_mode=True)
    dflt = np.asarray(env0._default_pose)
    joints = (dflt + 0.05 * rng.standard_normal((T, 29))).astype(np.float32)[None]
    vel = np.tile(np.array([0.3, 0.0, 0.0], np.float32), (1, T, 1))
    bank = MotionBank(joints=joints, root_vel=vel, height=np.zeros((K, T), np.float32), yaw_rate=np.zeros((K, T), np.float32),
                      keypoints=np.zeros((K, T, 8, 3), np.float32), length=np.full(K, T, np.int32), level=np.ones(K, np.int32),
                      category=np.zeros(K, np.int32), ids=np.array(["a#0"]), dt=0.02, split="train")
    env = G1TrackEnv(bank=bank, config=cfg, eval_mode=True)
    st = jax.jit(env.reset)(jax.random.PRNGKey(1))
    b = LiveObsBuilder(dflt, ramp_s=float(env._b_ramp[0]))
    b.clock.gait_freq = float(st.info["phase_dt"][0] / (2 * np.pi * 0.02))
    step = jax.jit(env.step)
    a = np.zeros(29, np.float32)
    for k in range(12):
        prev_leg = np.asarray(st.info["last_act"])              # the obs carries the PREVIOUS leg action
        st = step(st, a)
        t = min(int(np.floor(float(st.info["ref_t"]))), T - 1)   # the frame the env's features show (after its advance)
        b.push(RefFrame(q=joints[0, t], root_vel=vel[0, t], height=0.0, yaw_rate=0.0))
        d = st.data
        rs = RobotState(q=np.asarray(d.qpos[7:]), qd=np.asarray(d.qvel[6:]), linvel=np.asarray(env.get_local_linvel(d, "pelvis")),
                        gyro=np.asarray(env.get_gyro(d, "pelvis")),
                        gravity=np.asarray(d.site_xmat[env._pelvis_imu_site_id]).T @ np.array([0, 0, -1.0]))
        o = b.build(rs, prev_leg, np.zeros(17))
        assert np.allclose(o, np.asarray(st.obs["state"]), atol=1e-5), f"step {k}"
