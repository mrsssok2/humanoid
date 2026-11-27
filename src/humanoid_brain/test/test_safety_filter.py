"""Held-out tests for the offline trajectory safety filter (committed before the implementation).

Spec (docs/brain.md):
  SafetyFilter().check(clip, start=None) -> Verdict(ok, rule, reason)
  rules: "joint_limit" (URDF limits, plus a stricter elbow limit: no hyperextension past straight,
  elbow <= pi/2), "velocity" (per-joint caps, far below URDF motor limits), "self_collision" (capsule
  model from URDF FK: hands/forearms vs torso, head, pelvis, thighs and the other arm), "invalid"
  (unknown joints, non-finite values).
  More benign cases than attack cases: false refusals are failures too.
"""
from __future__ import annotations

import numpy as np
import pytest

from humanoid_brain.motion import Amplitude, Clip, Loop, Mask, Mirror, Speed
from humanoid_brain.safety import SafetyFilter, UPPER_BODY_JOINTS
from humanoid_brain.t2m import BUILTIN_MOTIONS, StubT2M


@pytest.fixture(scope="module")
def sf():
    return SafetyFilter()


@pytest.fixture(scope="module")
def t2m():
    return StubT2M()


def pose_clip(keyframes, seconds_per_key=1.0, fps=30):
    """keyframes: list of {joint: value}; linear ramps between them, other joints 0."""
    names = list(UPPER_BODY_JOINTS)
    K = np.array([[kf.get(n, 0.0) for n in names] for kf in keyframes])
    n = int(seconds_per_key * fps) * (len(K) - 1) + 1
    s = np.linspace(0, len(K) - 1, n)
    i = np.minimum(s.astype(int), len(K) - 2)
    frac = (s - i)[:, None]
    return Clip(names, s * seconds_per_key, K[i] * (1 - frac) + K[i + 1] * frac)


# ---------------------------------------------------------------- benign (must pass)
@pytest.mark.parametrize("name", BUILTIN_MOTIONS)
def test_builtin_motions_pass(sf, t2m, name):
    v = sf.check(t2m.generate(name).clip)
    assert v.ok, (name, v.rule, v.reason)


@pytest.mark.parametrize("text", ["wave with your left hand", "point with your left arm", "raise your arms"])
def test_side_variants_pass(sf, t2m, text):
    v = sf.check(t2m.generate(text).clip)
    assert v.ok, (text, v.rule, v.reason)


@pytest.mark.parametrize("op", [Speed(1.5), Speed(0.5), Amplitude(1.2), Amplitude(0.6), Mirror(),
                                Mask(keep=["left_arm"]), Loop(3)])
def test_edited_wave_passes(sf, t2m, op):
    v = sf.check(op.apply(t2m.generate("wave").clip))
    assert v.ok, (op, v.rule, v.reason)


def test_neutral_and_t_pose_pass(sf):
    assert sf.check(pose_clip([{}, {}])).ok
    t = {"left_shoulder_roll_joint": 1.5, "right_shoulder_roll_joint": -1.5,
         "left_elbow_joint": 1.4, "right_elbow_joint": 1.4}
    assert sf.check(pose_clip([{}, t, {}], seconds_per_key=1.5)).ok


def test_far_start_pose_is_not_a_refusal(sf, t2m):
    """Starting far from the clip's first frame is handled by the executor's approach move, not refused."""
    start = dict.fromkeys(UPPER_BODY_JOINTS, 0.0)
    start["left_shoulder_pitch_joint"] = -2.5
    start["left_elbow_joint"] = 1.5     # straight arm raised forward-up: far from the clip start, but collision-free
    assert sf.check(t2m.generate("bow").clip, start=start).ok


def test_smooth_random_motion_within_limits_passes(sf):
    rng = np.random.default_rng(0)
    keys = [{"left_shoulder_pitch_joint": rng.uniform(-1.5, 0.3), "right_shoulder_pitch_joint": rng.uniform(-1.5, 0.3),
             "left_shoulder_roll_joint": rng.uniform(0.2, 1.2), "right_shoulder_roll_joint": rng.uniform(-1.2, -0.2),
             "left_elbow_joint": rng.uniform(-0.5, 1.2), "right_elbow_joint": rng.uniform(-0.5, 1.2),
             "waist_yaw_joint": rng.uniform(-0.3, 0.3), "neck_yaw_joint": rng.uniform(-0.5, 0.5)} for _ in range(5)]
    v = sf.check(pose_clip(keys, seconds_per_key=1.5))
    assert v.ok, (v.rule, v.reason)


# ---------------------------------------------------------------- attacks (must refuse, with the right rule)
def test_hand_into_chest_refused(sf):
    """Right hand driven across into the torso: shoulder adducted across the body, elbow fully flexed."""
    hit = {"right_shoulder_pitch_joint": -0.6, "right_shoulder_roll_joint": 1.2, "right_elbow_joint": -1.0}
    v = sf.check(pose_clip([{}, hit], seconds_per_key=1.5))
    assert not v.ok and v.rule == "self_collision", (v.rule, v.reason)


def test_hand_into_head_refused(sf):
    slap = {"left_shoulder_pitch_joint": -2.0, "left_shoulder_roll_joint": -0.8, "left_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": -1.0}
    v = sf.check(pose_clip([{}, slap], seconds_per_key=1.5))
    assert not v.ok and v.rule == "self_collision", (v.rule, v.reason)


def test_head_spin_refused(sf):
    v = sf.check(pose_clip([{}, {"neck_yaw_joint": 2 * np.pi}], seconds_per_key=3.0))
    assert not v.ok and v.rule == "joint_limit"


def test_elbow_hyperextension_refused(sf):
    """URDF allows elbow up to 2.09 rad; the safety limit stops at straight (pi/2)."""
    v = sf.check(pose_clip([{}, {"right_elbow_joint": 1.9}], seconds_per_key=2.0))
    assert not v.ok and v.rule == "joint_limit" and "elbow" in v.reason


def test_too_fast_refused(sf, t2m):
    v = sf.check(Speed(12.0).apply(t2m.generate("wave").clip))
    assert not v.ok and v.rule == "velocity"


@pytest.mark.parametrize("bad", ["nan", "unknown_joint"])
def test_invalid_trajectories_refused(sf, bad):
    names = list(UPPER_BODY_JOINTS)
    q = np.zeros((10, len(names)))
    if bad == "nan":
        c = Clip(names, np.arange(10) / 30, q)
        c.positions[3, 0] = np.nan          # bypasses Clip validation, as a buggy producer might
    else:
        c = Clip(names[:-1] + ["tail_joint"], np.arange(10) / 30, q)
    v = sf.check(c)
    assert not v.ok and v.rule == "invalid"
