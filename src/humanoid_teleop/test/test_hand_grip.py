"""Held-out tests (committed before the code): hand open/close from MediaPipe hand landmarks (flag camera_hand_grip).

Spec (humanoid_teleop.retarget.hand_grip, pure Python + numpy):
  grip_from_landmarks(hand) -> float in [0, 1] | None
      0 = open, 1 = fist. Mean over index / middle / ring / pinky of the summed flexion at MCP, PIP, DIP (angles
      between consecutive bones wrist->MCP->PIP->DIP->TIP), mapped linearly from HandGripConfig.open_deg (-> 0) to
      fist_deg (-> 1) and clipped. Angles only, so it is the same for metric world landmarks and for image
      landmarks in pixels (any scale, any hand orientation). Thumb ignored (small, noisy flexion).
      Wrong shape (not 21 x 3) or non-finite -> None.
  HandGripFilter(cfg=HandGripConfig()).update(t, hands) -> {"left": GripState, "right": GripState}
      hands: {"left": (21, 3) | None, "right": ...} keyed by the SUBJECT's anatomical side (as HumanPose sends it).
      GripState(value: float | None, held: bool). Per side: first-order low-pass with time constant cfg.tau_s
      on the sample time t (no jump to the new value on one frame). No hand visible (None or invalid) -> hold the
      last value (held=True), indefinitely. Never seen -> value None. Sides are independent and never swapped.
  find_hand_joints(urdf_path) -> {"left": [names], "right": [names]}: movable (non-fixed) joints named
      "<side>_hand_*". G1+ (g1_pl) has none (fixed rubber hands): the grip cannot drive robot joints; it is
      published only (/humanoid/teleop/hand_grip). Upstream g1_29dof_with_hand (Dex3-1) has 7 per hand.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import synthetic_poses as sp
from humanoid_common.flags import DEFAULT_PATH, load_flags
from humanoid_common.paths import G1PL_URDF
from humanoid_teleop.pose_input import prepare_pose
from humanoid_teleop.retarget.hand_grip import (GripState, HandGripConfig, HandGripFilter, find_hand_joints,
                                                grip_from_landmarks)

UPSTREAM = Path(G1PL_URDF).parent


@pytest.mark.parametrize("side", ["left", "right"])
def test_open_and_fist(side):
    assert grip_from_landmarks(sp.make_hand(side, curl=0.0)) <= 0.05
    assert grip_from_landmarks(sp.make_hand(side, curl=1.0)) >= 0.95


@pytest.mark.parametrize("side", ["left", "right"])
def test_monotone_in_curl(side):
    g = [grip_from_landmarks(sp.make_hand(side, curl=c)) for c in np.linspace(0, 1, 11)]
    assert all(b >= a - 1e-9 for a, b in zip(g, g[1:])), g
    assert 0.3 < g[5] < 0.7, g[5]                 # half curl lands mid-range


@pytest.mark.parametrize("scale", [1.0, 640.0, 1e-3])
def test_scale_and_orientation_invariant(scale):
    ref = grip_from_landmarks(sp.make_hand("left", curl=0.6))
    for hand_dir, palm in [((1, 0, 0), None), ((0, 0, 1), (0, 1, 0)), ((0.3, -0.5, 0.8), None)]:
        h = sp.make_hand("left", hand=hand_dir, palm=palm, curl=0.6) * scale + 3.0 * scale
        assert grip_from_landmarks(h) == pytest.approx(ref, abs=0.02)


def test_bad_input_is_none():
    assert grip_from_landmarks(np.zeros((20, 3))) is None
    h = sp.make_hand("left")
    h[8, 1] = np.nan
    assert grip_from_landmarks(h) is None
    assert grip_from_landmarks(None) is None


def run(f, frames, t0=0.0, fps=30.0):
    out = None
    for k, hands in enumerate(frames):
        out = f.update(t0 + k / fps, hands)
    return out


def test_smoothed_not_instant_then_converges():
    f = HandGripFilter(HandGripConfig())
    run(f, [{"left": sp.make_hand("left", curl=0.0), "right": None}] * 10)
    first = f.update(10 / 30, {"left": sp.make_hand("left", curl=1.0), "right": None})["left"]
    assert isinstance(first, GripState) and first.value < 0.6 and not first.held
    out = run(f, [{"left": sp.make_hand("left", curl=1.0), "right": None}] * 30, t0=11 / 30)
    assert out["left"].value > 0.95                      # ~1 s later


def test_no_hand_holds_last_value_indefinitely():
    f = HandGripFilter(HandGripConfig())
    run(f, [{"left": sp.make_hand("left", curl=1.0), "right": None}] * 60)
    v = f.update(2.0, {"left": None, "right": None})["left"]
    assert v.held and v.value > 0.95
    late = f.update(20.0, {"left": None, "right": None})["left"]
    assert late.held and late.value == pytest.approx(v.value)
    bad = sp.make_hand("left")
    bad[3] = np.inf
    assert f.update(20.1, {"left": bad, "right": None})["left"].value == pytest.approx(v.value)


def test_never_seen_is_none():
    f = HandGripFilter(HandGripConfig())
    out = f.update(0.0, {"left": None, "right": None})
    assert out["left"].value is None and out["right"].value is None


def test_sides_independent_and_not_swapped():
    f = HandGripFilter(HandGripConfig())
    out = run(f, [{"left": sp.make_hand("left", curl=1.0), "right": sp.make_hand("right", curl=0.0)}] * 60)
    assert out["left"].value > 0.9 and out["right"].value < 0.1
    out = run(f, [{"left": None, "right": sp.make_hand("right", curl=1.0)}] * 60, t0=3.0)
    assert out["left"].value > 0.9 and out["left"].held          # left untouched by right-hand frames
    assert out["right"].value > 0.9


def test_mirrored_frame_unflipped_keeps_anatomical_side():
    """A sender that flipped before inference labels the subject's left fist as 'right'; unflip restores it."""
    pose = sp.make_pose()
    flipped_hands = {"left": sp.make_hand("left", curl=0.0) * [-1, 1, 1], "right": sp.make_hand("left", curl=1.0) * [-1, 1, 1]}
    _, _, hands = prepare_pose(pose, np.ones(33), flipped_hands, mirrored=True, unflip_mirrored=True)
    assert grip_from_landmarks(hands["left"]) > 0.95 and grip_from_landmarks(hands["right"]) < 0.05
    assert prepare_pose(pose, np.ones(33), flipped_hands, mirrored=True, unflip_mirrored=False) is None


def test_g1_plus_has_no_finger_joints():
    j = find_hand_joints(G1PL_URDF)
    assert j == {"left": [], "right": []}


def test_dex3_upstream_has_finger_joints():
    j = find_hand_joints(UPSTREAM / "g1_29dof_with_hand_rev_1_0.urdf")
    assert len(j["left"]) == 7 and len(j["right"]) == 7
    assert all(n.startswith("left_hand_") for n in j["left"])


def test_flag_exists_and_is_off():
    flags = load_flags(DEFAULT_PATH)
    assert flags.get("camera_hand_grip") is False
