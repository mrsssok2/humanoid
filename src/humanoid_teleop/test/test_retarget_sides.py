"""Held-out tests (committed before the fix): raw MediaPipe frames -> G1+ joint targets, left/right never swapped.

Frames here are written by hand directly in raw MediaPipe *world* axes (x = subject's left / image right,
y = down, z = away from the camera), NOT through any project helper that converts axes, so an axis or
label mix-up anywhere in the pipeline shows up as a swapped arm.

Spec for the mirrored-frame path (humanoid_teleop.pose_input):
  prepare_pose(pose_world, visibility, hands, mirrored, unflip_mirrored=False) -> (pose, vis, hands) | None
  * mirrored=False: returned unchanged.
  * mirrored=True means the sender flipped the image BEFORE inference, so MediaPipe's left/right labels and
    its x axis are those of the mirror image. Default (flag camera_unflip_mirrored_frames off): the frame is
    dropped (None) - never retargeted with swapped sides. With the flag on: x is negated and left/right
    landmarks (pose and hands) are swapped back, so the subject's real left drives the robot's left.
Tested on synthetic frames only (no real webcam recording exists yet).
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from humanoid_teleop.bridge import protocol as P
from humanoid_teleop.retarget import RetargetConfig, Retargeter
from humanoid_teleop.retarget.kinematics import URDFModel

REPO = Path(__file__).resolve().parents[3]
G1PL = REPO / "src/humanoid_description/urdf/upstream/g1_pl.urdf"
FEATURES = REPO / "config/features.yaml"

# MediaPipe Pose indices (from the MediaPipe docs, written out here on purpose)
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 2, 5, 7, 8
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_PINKY, R_PINKY, L_INDEX, R_INDEX, L_THUMB, R_THUMB = 17, 18, 19, 20, 21, 22
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 23, 24, 25, 26, 27, 28


def raw_frame(left_up=0.0, right_up=0.0):
    """Subject facing the camera; each arm swings from hanging (0) to straight overhead (1) in the
    coronal plane (out to the side, then up). Raw MediaPipe world axes, metres."""
    p = np.zeros((33, 3))
    up = np.array([0.0, -1.0, 0.0])
    p[NOSE] = (0.0, -0.70, -0.10)
    p[L_EYE], p[R_EYE] = (0.03, -0.73, -0.08), (-0.03, -0.73, -0.08)
    p[1], p[3], p[4], p[6] = (0.015, -0.73, -0.085), (0.045, -0.73, -0.075), (-0.015, -0.73, -0.085), (-0.045, -0.73, -0.075)
    p[L_EAR], p[R_EAR] = (0.075, -0.71, 0.0), (-0.075, -0.71, 0.0)
    p[9], p[10] = (0.025, -0.66, -0.09), (-0.025, -0.66, -0.09)
    for sgn, sh, el, wr, ix, pk, th, hip, kn, an, heel, foot, a in (
            (+1, L_SH, L_EL, L_WR, L_INDEX, L_PINKY, L_THUMB, L_HIP, L_KNEE, L_ANK, 29, 31, left_up),
            (-1, R_SH, R_EL, R_WR, R_INDEX, R_PINKY, R_THUMB, R_HIP, R_KNEE, R_ANK, 30, 32, right_up)):
        side = np.array([sgn, 0.0, 0.0])                       # subject's own side, outward
        p[hip] = (sgn * 0.09, 0.0, 0.0)
        p[kn] = (sgn * 0.09, 0.42, 0.0)
        p[an] = (sgn * 0.09, 0.84, 0.0)
        p[heel], p[foot] = p[an] + (0, 0.05, 0.05), p[an] + (0, 0.06, -0.15)
        p[sh] = (sgn * 0.18, -0.50, 0.0)
        th_ang = np.pi * a                                     # 0 = hanging, pi = overhead
        d = np.cos(th_ang) * -up + np.sin(th_ang) * side      # down -> out -> up
        p[el] = p[sh] + 0.28 * d
        p[wr] = p[el] + 0.25 * d
        p[ix] = p[wr] + 0.085 * d + (0, 0, -0.02)              # index toward the camera, pinky away
        p[pk] = p[wr] + 0.085 * d + (0, 0, 0.02)
        p[th] = p[wr] + 0.04 * d + (0, 0, -0.03)
    return p


def mediapipe_on_flipped_image(pose):
    """What MediaPipe reports if the image is flipped horizontally before inference: the mirror person.
    x is reflected and every left/right label is swapped."""
    pairs = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20),
             (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
    out = pose * np.array([-1.0, 1.0, 1.0])
    for a, b in pairs:
        out[[a, b]] = out[[b, a]]
    return out


def make_rt(mirror=False):
    return Retargeter(RetargetConfig(G1PL, mirror=mirror, smoothing=False, use_torso=False, use_head=False))


@pytest.fixture(scope="module")
def model():
    return URDFModel(G1PL)


def upper_arm_dir(model, joints, side):
    """Robot upper-arm direction (shoulder -> elbow) in the torso frame, via URDF FK."""
    ch = model.chain("torso_link", f"{side}_wrist_yaw_link")
    fr = ch.fk(np.array([joints[n] for n in ch.joint_names]))
    v = fr.joint_origin(f"{side}_elbow_joint") - fr.joint_origin(f"{side}_shoulder_roll_joint")
    return v / np.linalg.norm(v)


def assert_within_urdf_limits(model, joints):
    lim = model.limits()
    for n, v in joints.items():
        assert np.isfinite(v), n
        lo, hi = lim[n]
        assert lo - 1e-9 <= v <= hi + 1e-9, f"{n}={v:.3f} outside URDF [{lo:.3f}, {hi:.3f}]"


def raised(model, joints, side):
    return upper_arm_dir(model, joints, side)[2] > 0.6        # upper arm points up


def hanging(model, joints, side):
    return upper_arm_dir(model, joints, side)[2] < -0.8


# ---------------------------------------------------------------- sides are not swapped
@pytest.mark.parametrize("side", ["left", "right"])
def test_raised_hand_drives_same_robot_arm(model, side):
    rt = make_rt()
    frame = raw_frame(left_up=1.0 if side == "left" else 0.0, right_up=1.0 if side == "right" else 0.0)
    res = rt.retarget(frame, np.ones(33), t=0.0)
    other = "right" if side == "left" else "left"
    assert res.valid["left_arm"] and res.valid["right_arm"]
    assert_within_urdf_limits(model, res.joints)
    assert raised(model, res.joints, side), (side, upper_arm_dir(model, res.joints, side))
    assert hanging(model, res.joints, other), (other, upper_arm_dir(model, res.joints, other))


@pytest.mark.parametrize("side", ["left", "right"])
def test_raised_arm_goes_out_on_its_own_side(model, side):
    """Halfway (arm straight out sideways): the robot's left arm must point to robot +y, right to -y."""
    rt = make_rt()
    res = rt.retarget(raw_frame(**{f"{side}_up": 0.5}), np.ones(33), t=0.0)
    y = upper_arm_dir(model, res.joints, side)[1]
    assert (y > 0.8) if side == "left" else (y < -0.8), (side, y)


def test_camera_mirror_flag_swaps_on_purpose(model):
    """camera_mirror (default off) makes the robot act like a mirror: user's left -> robot's right."""
    res = make_rt(mirror=True).retarget(raw_frame(left_up=1.0), np.ones(33), t=0.0)
    assert raised(model, res.joints, "right") and hanging(model, res.joints, "left")


def test_recorded_stream_raise_left_then_right(model):
    """A recorded .hlm stream (scripts/landmark_stream.py format: [f64 t_recv][u32 len][datagram]) of the
    user raising the left hand, lowering it, then raising the right, replayed through decode -> retarget
    with smoothing on (as the node runs it). Limits hold on every frame; sides never swap."""
    rec = bytearray()
    script = ([(k / 30, 0.0) for k in range(31)] + [(1 - k / 30, 0.0) for k in range(31)]
              + [(0.0, k / 30) for k in range(31)])
    for i, (lu, ru) in enumerate(script):
        f = P.LandmarkFrame(session=7, seq=i, t_capture=100 + i / 30, t_send=100 + i / 30 + 0.004,
                            pose_world=raw_frame(lu, ru), pose_visibility=np.ones(33))
        d = P.encode(f)
        rec += struct.pack("<dI", 200 + i / 30, len(d)) + d
    rt = Retargeter(RetargetConfig(G1PL, smoothing=True, use_torso=False, use_head=False))
    off, k, out = 0, 0, []
    while off < len(rec):
        _, n = struct.unpack_from("<dI", rec, off)
        off += 12
        f = P.decode(bytes(rec[off:off + n]))
        off += n
        res = rt.retarget(f.pose_world, f.pose_visibility, t=f.t_capture)
        assert_within_urdf_limits(model, res.joints)
        out.append(res.joints)
        k += 1
    assert k == len(script)
    lz = [upper_arm_dir(model, j, "left")[2] for j in out]
    rz = [upper_arm_dir(model, j, "right")[2] for j in out]
    assert max(lz[25:35]) > 0.6 and max(rz[:62]) < -0.8          # left up, right stayed down
    assert lz[-1] < -0.8 and rz[-1] > 0.6                          # finally right up, left down


# ---------------------------------------------------------------- frames flipped before inference
def test_mirrored_frame_dropped_by_default():
    from humanoid_teleop.pose_input import prepare_pose
    flipped = mediapipe_on_flipped_image(raw_frame(left_up=1.0))
    assert prepare_pose(flipped, np.ones(33), None, mirrored=True) is None
    assert prepare_pose(flipped, np.ones(33), None, mirrored=True, unflip_mirrored=False) is None


def test_unmirrored_frame_passes_through_unchanged():
    from humanoid_teleop.pose_input import prepare_pose
    f = raw_frame(left_up=1.0)
    h = {"left": np.arange(63.0).reshape(21, 3), "right": None}
    pose, vis, hands = prepare_pose(f, np.ones(33), h, mirrored=False)
    np.testing.assert_array_equal(pose, f)
    assert hands["left"] is h["left"] and hands["right"] is None


def test_unflip_restores_real_sides(model):
    from humanoid_teleop.pose_input import prepare_pose
    real = raw_frame(left_up=1.0)
    vis = np.linspace(0.6, 1.0, 33)
    flipped = mediapipe_on_flipped_image(real)
    vis_flipped = mediapipe_on_flipped_image(np.column_stack([vis, vis, vis]))[:, 0]
    lh = np.random.default_rng(0).normal(size=(21, 3))
    hands_flipped = {"left": None, "right": lh * np.array([-1, 1, 1])}   # real left hand, labelled right + reflected
    pose, v, hands = prepare_pose(flipped, vis_flipped, hands_flipped, mirrored=True, unflip_mirrored=True)
    np.testing.assert_allclose(pose, real, atol=1e-12)
    np.testing.assert_allclose(v, vis, atol=1e-12)
    np.testing.assert_allclose(hands["left"], lh, atol=1e-12) and hands["right"] is None
    assert hands["right"] is None
    res = make_rt().retarget(pose, v, t=0.0)
    assert raised(model, res.joints, "left") and hanging(model, res.joints, "right")


def test_unflip_flag_exists_and_is_off():
    import yaml
    flags = yaml.safe_load(FEATURES.read_text())
    assert flags.get("camera_unflip_mirrored_frames") is False


def test_teleop_node_honours_mirrored_field():
    src = (REPO / "src/humanoid_teleop/humanoid_teleop/teleop_node.py").read_text()
    assert "prepare_pose" in src and "m.mirrored" in src and "camera_unflip_mirrored_frames" in src
