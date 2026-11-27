"""Held-out tests for camera-mode retargeting (committed before the implementation).

Robot facts used here were read directly from g1_pl.urdf, not from the retargeter:
  * zero pose: upper arm hangs down, forearm points forward (elbow bent 90 deg);
  * elbow +pi/2 = straight arm *about the joint axis*, elbow -1.047 = max flexion; but the link offsets
    (elbow 1.6 cm forward, wrist 1 cm low) make the joint-centre segments 79.4 deg apart at q = 0, so a
    human flexion f maps to elbow = pi/2 - f - ELBOW_OFFSET (ELBOW_OFFSET ~ 0.185 rad, computed by FK);
  * shoulder pitch < 0 raises the arm forward; left roll > 0 / right roll < 0 abducts;
  * waist = Rz(yaw) Rx(roll) Ry(pitch); neck = Ry(pitch) Rz(yaw).
Arm vectors are measured on the robot via URDF FK *in this file*:
  upper = shoulder_roll origin -> elbow origin, fore = elbow origin -> wrist_roll origin,
  hand = +X of wrist_yaw_link, palm = -Y (left) / +Y (right) of wrist_yaw_link.
"""
from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

import synthetic_poses as sp
from humanoid_teleop.retarget import OneEuroFilter, RetargetConfig, Retargeter
from humanoid_teleop.retarget.kinematics import URDFModel

REPO = Path(__file__).resolve().parents[3]
UPSTREAM = REPO / "src/humanoid_description/urdf/upstream"
G1PL = UPSTREAM / "g1_pl.urdf"
G1_29 = UPSTREAM / "g1_29dof_rev_1_0.urdf"
SIDES = ("left", "right")
ARM_JOINTS = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]


# ---------------------------------------------------------------- helpers
def make_rt(**kw):
    kw.setdefault("urdf_path", G1PL)
    kw.setdefault("smoothing", False)
    return Retargeter(RetargetConfig(**kw))


@pytest.fixture(scope="module")
def model():
    return URDFModel(G1PL)


def _elbow_offset():
    """pi/2 minus the joint-centre flexion angle of the robot arm at q = 0 (pure URDF geometry)."""
    fr = URDFModel(G1PL).chain("torso_link", "left_wrist_yaw_link").fk(np.zeros(7))
    s, e, w = (fr.joint_origin(f"left_{k}_joint") for k in ("shoulder_roll", "elbow", "wrist_roll"))
    return np.pi / 2 - np.radians(angle_deg(e - s, w - e))


def angle_deg(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def arm_vectors(model, side, joints):
    """Robot arm vectors in torso_link frame from URDF FK (test-side definition)."""
    ch = model.chain("torso_link", f"{side}_wrist_yaw_link")
    q = np.array([joints[n] for n in ch.joint_names])
    fr = ch.fk(q)
    s = fr.joint_origin(f"{side}_shoulder_roll_joint")
    e = fr.joint_origin(f"{side}_elbow_joint")
    w = fr.joint_origin(f"{side}_wrist_roll_joint")
    R = fr.tip[:3, :3]
    palm = R @ ([0, -1, 0] if side == "left" else [0, 1, 0])
    return dict(upper=e - s, fore=w - e, hand=R[:, 0], palm=palm)


def torso_rotation(model, joints):
    ch = model.chain("pelvis", "torso_link")
    return ch.fk(np.array([joints[n] for n in ch.joint_names])).tip[:3, :3]


def urdf_limits(path):
    out = {}
    for j in ET.parse(path).getroot().findall("joint"):
        lim = j.find("limit")
        if j.get("type") in ("revolute", "prismatic") and lim is not None:
            out[j.get("name")] = (float(lim.get("lower")), float(lim.get("upper")))
    return out


ELBOW_OFFSET = None  # filled lazily (needs angle_deg)


def elbow_offset():
    global ELBOW_OFFSET
    if ELBOW_OFFSET is None:
        ELBOW_OFFSET = _elbow_offset()
    return ELBOW_OFFSET


def assert_within_limits(joints, limits):
    for n, v in joints.items():
        assert np.isfinite(v), n
        lo, hi = limits[n]
        assert lo - 1e-9 <= v <= hi + 1e-9, f"{n}={v} outside [{lo}, {hi}]"


# ---------------------------------------------------------------- kinematics sanity (independent of IK)
def test_fk_zero_pose_matches_urdf_reading(model):
    zero = {f"{s}_{j}_joint": 0.0 for s in SIDES for j in ARM_JOINTS}
    for side in SIDES:
        v = arm_vectors(model, side, zero)
        assert angle_deg(v["upper"], [0, 0, -1]) < 8
        assert angle_deg(v["fore"], [1, 0, 0]) < 8
        assert angle_deg(v["hand"], [1, 0, 0]) < 2


def test_limits_come_from_urdf():
    rt = make_rt()
    ref = urdf_limits(G1PL)
    for n, (lo, hi) in rt.limits.items():
        assert ref[n] == pytest.approx((lo, hi)), n


# ---------------------------------------------------------------- semantic poses
def test_neutral_pose_maps_to_zero():
    res = make_rt().retarget(sp.make_pose(), t=0.0)
    assert 0.12 < elbow_offset() < 0.25  # sanity: the geometric offset described in the docstring
    for s in SIDES:
        for j in ARM_JOINTS:
            expect = -elbow_offset() if j == "elbow" else 0.0
            assert abs(res.joints[f"{s}_{j}_joint"] - expect) < 0.15, (s, j, res.joints[f"{s}_{j}_joint"])


def test_t_pose():
    pose = sp.make_pose(left=dict(upper=(0, 1, 0), fore=(0, 1, 0), hand=(0, 1, 0), palm=(0, 0, -1)),
                        right=dict(upper=(0, -1, 0), fore=(0, -1, 0), hand=(0, -1, 0), palm=(0, 0, -1)))
    j = make_rt().retarget(pose, t=0.0).joints
    assert j["left_shoulder_roll_joint"] == pytest.approx(np.pi / 2, abs=0.25)
    assert j["right_shoulder_roll_joint"] == pytest.approx(-np.pi / 2, abs=0.25)
    for s in SIDES:
        assert j[f"{s}_elbow_joint"] == pytest.approx(np.pi / 2 - elbow_offset(), abs=0.1)


def test_arms_forward_point():
    arm = dict(upper=(1, 0, 0), fore=(1, 0, 0), hand=(1, 0, 0))
    j = make_rt().retarget(sp.make_pose(left=arm, right=arm), t=0.0).joints
    for s in SIDES:
        assert j[f"{s}_shoulder_pitch_joint"] == pytest.approx(-np.pi / 2, abs=0.25)
        assert j[f"{s}_elbow_joint"] == pytest.approx(np.pi / 2 - elbow_offset(), abs=0.1)


def test_arms_up(model):
    arm = dict(upper=(0, 0, 1), fore=(0, 0, 1), hand=(0, 0, 1))
    pose = sp.make_pose(left={**arm, "palm": (0, -1, 0)}, right={**arm, "palm": (0, 1, 0)})
    j = make_rt().retarget(pose, t=0.0).joints
    for s in SIDES:
        v = arm_vectors(model, s, j)
        assert angle_deg(v["upper"], [0, 0, 1]) < 10
        assert angle_deg(v["fore"], [0, 0, 1]) < 10


@pytest.mark.parametrize("flex_deg", [0, 45, 90, 135])
def test_elbow_bent_sagittal(flex_deg):
    f = np.radians(flex_deg)
    fore = (np.sin(f), 0, -np.cos(f))  # 0 = straight down, 90 = forward, 135 = forward-up
    pose = sp.make_pose(left=dict(fore=fore, hand=fore), right=dict(fore=fore, hand=fore))
    j = make_rt().retarget(pose, t=0.0).joints
    for s in SIDES:
        assert j[f"{s}_elbow_joint"] == pytest.approx(np.pi / 2 - f - elbow_offset(), abs=0.12)
        assert abs(j[f"{s}_shoulder_pitch_joint"]) < 0.2


def test_wave_sequence(model):
    rt = make_rt()
    limits = urdf_limits(G1PL)
    for k, t in enumerate(np.linspace(0, 2, 40)):
        sway = 0.5 * np.sin(2 * np.pi * t)  # forearm waves +-29 deg in the frontal plane
        fore = (0.1, -np.sin(sway), np.cos(sway))
        right = dict(upper=sp.unit((0.2, -1, -0.15)), fore=fore, hand=fore, palm=(1, 0, 0))
        res = rt.retarget(sp.make_pose(right=right), t=float(t))
        assert_within_limits(res.joints, limits)
        v = arm_vectors(model, "right", res.joints)
        assert angle_deg(v["upper"], right["upper"]) < 8, k
        assert angle_deg(v["fore"], fore) < 8, k


def test_point_at_target_direction(model):
    """'Point at the box': straight arm toward a direction in front/side/up."""
    rt = make_rt()
    for d in [(1, 0.3, 0.2), (1, -0.2, 0.5), (0.6, 0.8, 0.0), (1, 0, -0.4)]:
        d = sp.unit(d)
        left = dict(upper=d, fore=d, hand=d, palm=sp.unit(np.cross(d, (0, 0, 1))) if abs(d[2]) < 0.9 else (0, -1, 0))
        j = rt.retarget(sp.make_pose(left=left), t=0.0).joints
        v = arm_vectors(model, "left", j)
        assert angle_deg(v["upper"], d) < 8 and angle_deg(v["fore"], d) < 8, d


def test_random_reachable_poses(model):
    """Poses generated from random robot configurations must be recovered (solver convergence)."""
    rng = np.random.default_rng(0)
    rt = make_rt()
    limits = urdf_limits(G1PL)
    ch = model.chain("torso_link", "left_wrist_yaw_link")
    lo, hi = np.array(ch.lower), np.array(ch.upper)
    ok_arm = ok_hand = 0
    n = 150
    for _ in range(n):
        q = lo + (hi - lo) * (0.05 + 0.9 * rng.random(len(lo)))
        joints = dict(zip(ch.joint_names, q))
        v = arm_vectors(model, "left", joints)
        rt.reset()
        res = rt.retarget(sp.make_pose(left=v), t=0.0)
        assert_within_limits(res.joints, limits)
        w = arm_vectors(model, "left", res.joints)
        ok_arm += max(angle_deg(w["upper"], v["upper"]), angle_deg(w["fore"], v["fore"])) < 5
        ok_hand += max(angle_deg(w["hand"], v["hand"]), angle_deg(w["palm"], v["palm"])) < 10
    assert ok_arm / n >= 0.95, ok_arm / n
    assert ok_hand / n >= 0.90, ok_hand / n


# ---------------------------------------------------------------- limits / robustness
def test_limits_respected_on_garbage_input():
    rng = np.random.default_rng(1)
    rt = make_rt(smoothing=True)
    limits = urdf_limits(G1PL)
    for k in range(200):
        lm = rng.normal(scale=0.6, size=(33, 3))
        res = rt.retarget(lm, t=k / 30)
        assert_within_limits(res.joints, limits)


def test_nan_and_low_visibility_hold_last_value():
    rt = make_rt()
    good = rt.retarget(sp.make_pose(left=dict(upper=(1, 0, 0), fore=(1, 0, 0), hand=(1, 0, 0))), t=0.0)
    lm = sp.make_pose(left=dict(upper=(0, 1, 0)), right=dict(fore=(0, 0, -1), hand=(0, 0, -1)))
    vis = np.ones(33)
    vis[sp.L_WR] = 0.1
    res = rt.retarget(lm, visibility=vis, t=1 / 30)
    assert not res.valid["left_arm"] and res.valid["right_arm"]
    for j in ARM_JOINTS:
        assert res.joints[f"left_{j}_joint"] == pytest.approx(good.joints[f"left_{j}_joint"])
    assert res.joints["right_elbow_joint"] == pytest.approx(np.pi / 2, abs=0.2)  # right arm did update
    lm2 = lm.copy()
    lm2[sp.R_EL] = np.nan
    res2 = rt.retarget(lm2, t=2 / 30)
    assert not res2.valid["right_arm"]
    assert all(np.isfinite(v) for v in res2.joints.values())


def test_mirror_swaps_sides(model):
    left = dict(upper=sp.unit((0.5, 0.6, 0.2)), fore=sp.unit((0.3, 0.2, 0.9)), hand=sp.unit((0.3, 0.2, 0.9)))
    right = dict(upper=(0, 0, -1), fore=(1, 0, 0), hand=(1, 0, 0))
    pose = sp.make_pose(left=left, right=right)
    j = make_rt(mirror=True).retarget(pose, t=0.0).joints
    flip = np.array([1, -1, 1])
    vr = arm_vectors(model, "right", j)  # robot right copies human left, reflected
    assert angle_deg(vr["upper"], flip * left["upper"]) < 8
    assert angle_deg(vr["fore"], flip * left["fore"]) < 8
    vl = arm_vectors(model, "left", j)
    assert angle_deg(vl["upper"], flip * np.array(right["upper"])) < 8


# ---------------------------------------------------------------- torso and head
def test_torso_yaw_roll():
    j = make_rt(use_torso=True).retarget(sp.make_pose(torso_ypr=(0.4, 0.2, 0.1)), t=0.0).joints
    assert j["waist_yaw_joint"] == pytest.approx(0.4, abs=0.05)
    assert j["waist_roll_joint"] == pytest.approx(0.2, abs=0.05)
    assert j["waist_pitch_joint"] == pytest.approx(0.1, abs=0.05)


def test_torso_clipped_and_arms_compensate(model):
    """Lean 0.9 rad forward (> 0.52 limit): waist clips, arms keep their *world* direction."""
    left = dict(upper=sp.unit((0.3, 0.3, -1)), fore=(1, 0, 0), hand=(1, 0, 0))
    pose = sp.make_pose(left=left, torso_ypr=(0.0, 0.0, 0.9))
    j = make_rt(use_torso=True).retarget(pose, t=0.0).joints
    assert j["waist_pitch_joint"] == pytest.approx(0.52, abs=1e-6)
    R_human = sp.ry(0.9)
    R_robot = torso_rotation(model, j)
    v = arm_vectors(model, "left", j)
    assert angle_deg(R_robot @ v["upper"], R_human @ sp.unit(left["upper"])) < 8
    assert angle_deg(R_robot @ v["fore"], R_human @ sp.unit(left["fore"])) < 8


def test_torso_disabled_keeps_waist_zero():
    j = make_rt(use_torso=False).retarget(sp.make_pose(torso_ypr=(0.4, 0.2, 0.1)), t=0.0).joints
    for n in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"):
        assert j.get(n, 0.0) == 0.0


@pytest.mark.parametrize("yaw,pitch", [(0.5, 0.0), (-0.8, 0.3), (0.0, -0.3)])
def test_head(yaw, pitch):
    j = make_rt(use_head=True).retarget(sp.make_pose(head_yp=(yaw, pitch)), t=0.0).joints
    assert j["neck_yaw_joint"] == pytest.approx(yaw, abs=0.06)
    assert j["neck_pitch_joint"] == pytest.approx(pitch, abs=0.06)


def test_model_without_neck():
    rt = make_rt(urdf_path=G1_29, use_head=True)
    j = rt.retarget(sp.make_pose(head_yp=(0.5, 0.0)), t=0.0).joints
    assert not any("neck" in n for n in j)
    assert_within_limits(j, urdf_limits(G1_29))


# ---------------------------------------------------------------- hands (optional MediaPipe Hands input)
@pytest.mark.parametrize("curl,lo,hi", [(0.0, 0.0, 0.15), (0.5, 0.35, 0.65), (1.0, 0.8, 1.0)])
def test_finger_curl(curl, lo, hi):
    hands = {s: sp.make_hand(s, curl=curl) for s in SIDES}
    res = make_rt(use_hands=True).retarget(sp.make_pose(), t=0.0, hands=hands)
    for s in SIDES:
        for finger in ("index", "middle", "ring", "pinky"):
            assert lo <= res.hand_curl[s][finger] <= hi, (s, finger, res.hand_curl[s][finger])


# ---------------------------------------------------------------- smoothing
def test_one_euro_constant_and_step():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    for k in range(10):
        assert f(2.5, k / 30) == pytest.approx(2.5)
    ys = [f(3.5, (10 + k) / 30) for k in range(60)]
    assert 2.5 < ys[0] < 3.5          # lags, no overshoot
    assert all(a <= b + 1e-12 for a, b in zip(ys, ys[1:]))
    assert ys[-1] == pytest.approx(3.5, abs=0.02)
    assert np.isfinite(f(3.5, (10 + 59) / 30))  # duplicate timestamp must not blow up


def test_one_euro_beta_reduces_lag_on_fast_motion():
    t = np.arange(60) / 30
    x = 2.0 * t  # 2 rad/s ramp
    lag = {}
    for beta in (0.0, 1.0):
        f = OneEuroFilter(min_cutoff=1.0, beta=beta)
        y = [f(xi, ti) for xi, ti in zip(x, t)]
        lag[beta] = x[-1] - y[-1]
    assert lag[1.0] < 0.5 * lag[0.0]


def test_smoothing_reduces_jitter_with_bounded_lag():
    rng = np.random.default_rng(2)
    base = sp.make_pose(left=dict(upper=sp.unit((0.3, 0.5, -0.6)), fore=sp.unit((1, 0.2, 0.3))))
    out = {}
    for smooth in (False, True):
        rt = make_rt(smoothing=smooth)
        vals = [rt.retarget(base + rng.normal(scale=0.01, size=base.shape), t=k / 30).joints["left_elbow_joint"]
                for k in range(120)]
        out[smooth] = np.std(vals[30:])
    assert out[True] < 0.5 * out[False], out
    rt = make_rt(smoothing=True)
    for k in range(30):
        rt.retarget(sp.make_pose(), t=k / 30)
    target = make_rt().retarget(sp.make_pose(left=dict(fore=(0, 0, -1), hand=(0, 0, -1))), t=0).joints["left_elbow_joint"]
    for k in range(30, 45):  # 0.5 s after a step
        y = rt.retarget(sp.make_pose(left=dict(fore=(0, 0, -1), hand=(0, 0, -1))), t=k / 30).joints["left_elbow_joint"]
    assert abs(y - target) < 0.1


def test_runtime_budget():
    rt = make_rt(smoothing=True, use_torso=True, use_head=True)
    pose = sp.make_pose(left=dict(upper=sp.unit((0.3, 0.5, -0.6))))
    rt.retarget(pose, t=0.0)
    t0 = time.perf_counter()
    n = 60
    for k in range(n):
        rt.retarget(pose, t=(k + 1) / 30)
    ms = (time.perf_counter() - t0) / n * 1e3
    print(f"retarget: {ms:.2f} ms/frame")
    assert ms < 33, ms  # must keep up with a 30 fps webcam on the host CPU


def test_worst_case_frame_time_on_bad_input():
    """Occlusion / garbage streams must not stall a 30 fps loop (multi-seed restarts are expensive)."""
    rng = np.random.default_rng(3)
    rt = make_rt(smoothing=True)
    times = []
    for k in range(90):
        lm = rng.normal(scale=0.6, size=(33, 3))
        t0 = time.perf_counter()
        rt.retarget(lm, t=k / 30)
        times.append((time.perf_counter() - t0) * 1e3)
    p95, mx = np.percentile(times, 95), max(times)
    print(f"bad-input frame time: mean {np.mean(times):.1f} ms, p95 {p95:.1f} ms, max {mx:.1f} ms")
    assert p95 < 33 and mx < 80, (p95, mx)
