"""Held-out tests (committed before the code): FULL-BODY emulator legs (flag camera_full_body). KINEMATIC: the base is
set directly, the legs never carry weight; the robot's pose copies the operator's.

Spec (humanoid_teleop.retarget.legs, pure Python):
  leg_angles(P_robot (33, 3) in robot axes, R_pelvis (3x3), side) -> {6 '<side>_*' leg joints} | None
    direction matching on the real G1+ chain (hip_pitch -> hip_roll -> hip_yaw -> knee -> ankle_pitch -> ankle_roll):
    thigh = hip -> knee, shank = knee -> ankle, foot = heel -> foot index (MediaPipe 23..32), all in the pelvis frame.
    hip pitch / roll from the thigh, knee = thigh-shank angle, hip yaw from foot (and shank) direction, ankle pitch
    from the foot, ankle roll = 0 (not observable from one foot vector). None if a landmark is non-finite.
  load_legs_config(path=None) -> LegsConfig (src/humanoid_teleop/config/legs.yaml: calib_s, calib_max_spread_rad,
    tau_s, min_visibility; fails closed).
  LegFollower(cfg).update(t, pose_mp, visibility, R_pelvis) -> LegState(q {12 LEG_JOINTS} | None,
    valid {"left", "right"}, state calibrating | active | held)
    * neutral offsets = median over calib_s of still standing frames (subtracted: standing = robot stand pose);
    * per leg: hip/knee/ankle/heel/foot visibility >= min_visibility, else that leg HOLDS (valid False) while the other
      follows; no pose -> everything holds (state held); never seen -> None;
    * first-order low-pass (tau_s). NOT clamped here: the safety node's LegGate clamps (URDF limits tightened by
      safety.yaml legs.joint_limit_overrides) and stop wins there.
  Sides: MediaPipe 23/25/27/29/31 are the subject's LEFT -> robot LEFT leg (checked with URDF FK, no mirror).
"""
from __future__ import annotations

import numpy as np
import pytest

import synthetic_poses as sp
from synthetic_legs import M, leg_points, legs_q, make_pose_legs
from humanoid_common.flags import DEFAULT_PATH, load_flags
from humanoid_common.joints import LEG_JOINTS
from humanoid_teleop.retarget.landmarks import mp_to_robot
from humanoid_teleop.retarget.legs import LegFollower, leg_angles, load_legs_config

I3 = np.eye(3)
FPS = 30.0
SIDE_IDX = {"left": (23, 25, 27, 29, 31), "right": (24, 26, 28, 30, 32)}


def angles(q):
    P = mp_to_robot(make_pose_legs(q))
    return {**leg_angles(P, I3, "left"), **leg_angles(P, I3, "right")}


def follow(pose, secs=2.0, vis=None, f=None, t=0.0):
    cfg = load_legs_config()
    if f is None:
        f = LegFollower(cfg)
        for _ in range(int((cfg.calib_s + 0.5) * FPS)):
            out = f.update(t, make_pose_legs(), np.ones(33), I3)
            t += 1 / FPS
        assert out.state == "active"
    for _ in range(int(secs * FPS)):
        out = f.update(t, pose, np.ones(33) if vis is None else vis, I3)
        t += 1 / FPS
    return f, out, t


# ---------------------------------------------------------------- exact inversion of the robot's own legs
@pytest.mark.parametrize("seed", range(12))
def test_roundtrip_random_poses(seed):
    rng = np.random.default_rng(seed)
    q = {}
    for s, sg in (("left", 1), ("right", -1)):
        q.update({f"{s}_hip_pitch_joint": rng.uniform(-1.2, 0.4), f"{s}_hip_roll_joint": sg * rng.uniform(-0.15, 0.45),
                  f"{s}_hip_yaw_joint": rng.uniform(-0.4, 0.4), f"{s}_knee_joint": rng.uniform(0.05, 1.6),
                  f"{s}_ankle_pitch_joint": rng.uniform(-0.5, 0.3), f"{s}_ankle_roll_joint": 0.0})
    got = angles(q)
    for n in LEG_JOINTS:
        assert got[n] == pytest.approx(q[n], abs=np.radians(3)), (n, got[n], q[n])


def test_stand_is_zero():
    got = angles(legs_q())
    assert all(abs(v) < 1e-6 for v in got.values())


# ---------------------------------------------------------------- semantics on the robot (FK), sides not swapped
def test_lift_left_knee():
    _, out, _ = follow(make_pose_legs(legs_q(left_hip_pitch=-1.4, left_knee=1.5, left_ankle_pitch=-0.1)))
    L, R = leg_points(out.q, "left"), leg_points(out.q, "right")
    assert L["knee"][0] > 0.2 and L["knee"][2] > R["knee"][2] + 0.15         # robot's LEFT knee up and forward
    assert all(abs(out.q[n]) < 0.03 for n in LEG_JOINTS if n.startswith("right_"))


@pytest.mark.parametrize("side,sign", [("left", 1), ("right", -1)])
def test_leg_out_to_the_side(side, sign):
    _, out, _ = follow(make_pose_legs(legs_q(**{f"{side}_hip_roll": sign * 0.4})))
    a = leg_points(out.q, side)["ankle"]
    a0 = leg_points({}, side)["ankle"]
    assert sign * (a[1] - a0[1]) > 0.15                                     # that foot goes out to ITS side
    other = "right" if side == "left" else "left"
    assert all(abs(out.q[n]) < 0.03 for n in LEG_JOINTS if n.startswith(other))


def test_squat_both_legs():
    q = legs_q(left_hip_pitch=-1.1, left_knee=1.9, left_ankle_pitch=-0.8, right_hip_pitch=-1.1, right_knee=1.9,
               right_ankle_pitch=-0.8)
    _, out, _ = follow(make_pose_legs(q))
    for n in ("left_knee_joint", "right_knee_joint"):
        assert out.q[n] > 1.7


# ---------------------------------------------------------------- calibration, visibility, hold, filter
def test_calibration_removes_standing_bias():
    bent = make_pose_legs(legs_q(left_knee=0.12, right_knee=0.1, left_hip_pitch=-0.05, right_hip_pitch=-0.05))
    cfg = load_legs_config()
    f = LegFollower(cfg)
    t = 0.0
    for _ in range(int((cfg.calib_s + 0.5) * FPS)):
        out = f.update(t, bent, np.ones(33), I3)
        t += 1 / FPS
    assert out.state == "active" and all(abs(v) < 1e-6 for v in out.q.values())


def test_never_seen_none_and_calibrating():
    f = LegFollower(load_legs_config())
    out = f.update(0.0, make_pose_legs(), np.ones(33), I3)
    assert out.q is None and out.state == "calibrating"


def test_low_visibility_leg_holds_other_follows():
    f, out, t = follow(make_pose_legs(legs_q(left_knee=1.0, left_hip_pitch=-0.8)))
    held = {n: out.q[n] for n in LEG_JOINTS if n.startswith("left_")}
    vis = np.ones(33)
    vis[list(SIDE_IDX["left"])] = 0.1
    _, out, _ = follow(make_pose_legs(legs_q(right_knee=1.0, right_hip_pitch=-0.8)), vis=vis, f=f, t=t)
    assert out.valid == {"left": False, "right": True}
    for n, v in held.items():
        assert out.q[n] == pytest.approx(v, abs=1e-9)
    assert out.q["right_knee_joint"] > 0.9


def test_pose_loss_holds_everything():
    f, out, t = follow(make_pose_legs(legs_q(left_knee=1.0, left_hip_pitch=-0.8)))
    last = dict(out.q)
    h = f.update(t, None, None, I3)
    assert h.state == "held" and h.q == last
    assert f.update(t + 20, make_pose_legs(), np.zeros(33), I3).q == last


def test_smoothing_not_instant():
    f, _, t = follow(make_pose_legs(), secs=0.5)
    out = f.update(t, make_pose_legs(legs_q(left_knee=1.2, left_hip_pitch=-0.6)), np.ones(33), I3)
    assert 0 <= out.q["left_knee_joint"] < 0.6


def test_flag_off():
    assert load_flags(DEFAULT_PATH).get("camera_full_body") is False


def test_bad_values_none():
    P = mp_to_robot(make_pose_legs())
    P[25, 0] = np.nan
    assert leg_angles(P, I3, "left") is None
    assert leg_angles(P, I3, "right") is not None


# ---------------------------------------------------------------- added (held-out, before the fix) 2026-11-28 22:06
# Mock teach check run 2: a deep kick (hip flexion > 90 deg, knee 2.6) came out with left hip YAW -1.69 rad, so the
# unsafe-clip refusal named the hip yaw instead of the knee. Spec: the yaw estimate is sign-safe when the knee is
# folded (foot direction flips with cos(knee + ankle)) and continuous through hip flexion > 90 deg.
@pytest.mark.parametrize("seed", range(10))
def test_roundtrip_deep_hip_flexion(seed):
    rng = np.random.default_rng(100 + seed)
    q = {}
    for s, sg in (("left", 1), ("right", -1)):
        q.update({f"{s}_hip_pitch_joint": rng.uniform(-2.0, -1.6), f"{s}_hip_roll_joint": sg * rng.uniform(-0.1, 0.3),
                  f"{s}_hip_yaw_joint": rng.uniform(-0.4, 0.4), f"{s}_knee_joint": rng.uniform(1.8, 2.6),
                  f"{s}_ankle_pitch_joint": rng.uniform(-0.5, 0.3), f"{s}_ankle_roll_joint": 0.0})
    got = angles(q)
    for n in LEG_JOINTS:
        assert got[n] == pytest.approx(q[n], abs=np.radians(3)), (n, got[n], q[n])


def test_yaw_continuous_through_hip_flexion():
    prev = None
    for hp in np.linspace(0.0, -2.0, 41):
        got = angles(legs_q(left_hip_pitch=hp, left_knee=2.0 * min(1.0, -hp / 1.2), left_ankle_pitch=-0.2))
        y = got["left_hip_yaw_joint"]
        assert abs(y) < np.radians(3), (hp, y)
        if prev is not None:
            assert abs(y - prev) < 0.05
        prev = y


def test_deep_kick_refusal_names_the_knee():
    from humanoid_safety.full_body_clip import check_full_body
    from humanoid_brain.motion import Clip
    from humanoid_safety.full_body_clip import FULL_BODY_JOINTS
    q = angles(legs_q(left_hip_pitch=-1.95, left_knee=2.6, left_ankle_pitch=-0.3))
    row = {n: 0.0 for n in FULL_BODY_JOINTS}
    row.update({"right_shoulder_roll_joint": -0.3, "left_shoulder_roll_joint": 0.3, "base_z": 0.81, **q})
    rest = {**row, **{n: 0.0 for n in LEG_JOINTS}}
    frames = [rest] * 5 + [{**rest, **{n: rest[n] + (row[n] - rest[n]) * k / 40 for n in LEG_JOINTS}} for k in range(41)]
    t = np.arange(len(frames)) / 10.0                              # slow: no speed cap involved
    clip = Clip(list(FULL_BODY_JOINTS), t, np.array([[f[n] for n in FULL_BODY_JOINTS] for f in frames]))
    v = check_full_body(clip)
    assert not v.ok and "knee" in v.reason, v.reason
