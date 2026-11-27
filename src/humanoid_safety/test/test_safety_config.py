"""Held-out tests (committed before the fix): safety clamps come from config, not from code.

Spec:
  src/humanoid_safety/config/safety.yaml holds every speed / joint clamp:
    joint_limit_overrides: {joint: [lower|null, upper|null]}   (rad; may only TIGHTEN the URDF limits)
    velocity_caps_rad_s:   {shoulder|elbow|wrist|waist|neck: cap}
    default_velocity_cap_rad_s, approach_speed_fraction
  humanoid_safety.config.load_safety_config(path=None) -> SafetyConfig (fails closed: ValueError on
    missing keys, unknown joints/groups, non-finite or non-positive caps, fraction outside (0, 1]).
  SafetyFilter(urdf=..., config=None | SafetyConfig | path); sf.vcap(joint) -> rad/s; StreamGate uses sf.vcap.
  The safety node takes a `safety_config` parameter.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import yaml

from humanoid_brain.motion import Clip, Speed
from humanoid_brain.t2m import StubT2M
from humanoid_safety.stream_gate import StreamGate
from humanoid_safety.trajectory_filter import UPPER_BODY_JOINTS, SafetyFilter

PKG = Path(__file__).resolve().parents[1]
CFG = PKG / "config/safety.yaml"
ZERO = dict.fromkeys(UPPER_BODY_JOINTS, 0.0)
GROUPS = ("shoulder", "elbow", "wrist", "waist", "neck")


def group(name):
    return next(g for g in GROUPS if g in name)


def write_cfg(tmp_path, **changes):
    d = yaml.safe_load(CFG.read_text())
    for k, v in changes.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            d[k] = {**d[k], **v}
        else:
            d[k] = v
    p = tmp_path / "safety.yaml"
    p.write_text(yaml.safe_dump(d))
    return p


@pytest.fixture(scope="module")
def raw():
    return yaml.safe_load(CFG.read_text())


@pytest.fixture(scope="module")
def sf():
    return SafetyFilter()


# ---------------------------------------------------------------- the default config is what the filter uses
def test_config_file_has_every_clamp(raw):
    assert set(raw["velocity_caps_rad_s"]) == set(GROUPS)
    assert {"left_elbow_joint", "right_elbow_joint"} <= set(raw["joint_limit_overrides"])
    assert raw["default_velocity_cap_rad_s"] > 0 and 0 < raw["approach_speed_fraction"] <= 1


def test_filter_velocity_caps_equal_config(sf, raw):
    for n in UPPER_BODY_JOINTS:
        assert sf.vcap(n) == pytest.approx(raw["velocity_caps_rad_s"][group(n)]), n


def test_filter_joint_limits_follow_config(sf, raw):
    urdf = sf.model.limits()
    for n in UPPER_BODY_JOINTS:
        lo, hi = urdf[n]
        o_lo, o_hi = raw["joint_limit_overrides"].get(n, [None, None])
        assert sf.limits[n][0] == pytest.approx(lo if o_lo is None else max(lo, o_lo)), n
        assert sf.limits[n][1] == pytest.approx(hi if o_hi is None else min(hi, o_hi)), n


def test_stream_gate_step_follows_config(sf, raw):
    g = StreamGate(sf, rate_hz=50)
    out = g.step({"left_shoulder_pitch_joint": -1.0}, 0.0, 0.0, ZERO)
    assert out.command["left_shoulder_pitch_joint"] == pytest.approx(-raw["velocity_caps_rad_s"]["shoulder"] / 50)


# ---------------------------------------------------------------- changing the file changes behaviour
def test_tighter_velocity_cap_from_file_refuses_wave(tmp_path):
    wave = StubT2M().generate("wave").clip
    assert SafetyFilter().check(wave).ok
    tight = SafetyFilter(config=write_cfg(tmp_path, velocity_caps_rad_s={"shoulder": 0.2, "elbow": 0.2}))
    v = tight.check(wave)
    assert not v.ok and v.rule == "velocity" and "cap 0.2" in v.reason
    g = StreamGate(tight, rate_hz=50)
    assert g.step({"left_elbow_joint": 1.0}, 0.0, 0.0, ZERO).command["left_elbow_joint"] == pytest.approx(0.2 / 50)


def test_tighter_joint_limit_from_file(tmp_path):
    # arm held forward (pitch -0.8) so the near-straight elbow keeps the hand clear of the pelvis
    goal = {"right_shoulder_pitch_joint": -0.8, "right_elbow_joint": 1.2}
    clip = Clip(list(UPPER_BODY_JOINTS), np.linspace(0, 2, 61),
                np.outer(np.linspace(0, 1, 61), [goal.get(n, 0.0) for n in UPPER_BODY_JOINTS]))
    assert SafetyFilter().check(clip).ok
    tight = SafetyFilter(config=write_cfg(tmp_path, joint_limit_overrides={"right_elbow_joint": [None, 1.0]}))
    v = tight.check(clip)
    assert not v.ok and v.rule == "joint_limit" and "right_elbow_joint" in v.reason


def test_config_cannot_loosen_urdf_limits(tmp_path):
    loose = SafetyFilter(config=write_cfg(tmp_path, joint_limit_overrides={"left_elbow_joint": [-9.0, 9.0]}))
    lo, hi = loose.model.limits()["left_elbow_joint"]
    assert loose.limits["left_elbow_joint"] == pytest.approx((lo, hi))


def test_approach_fraction_from_file(tmp_path):
    bow = StubT2M().generate("bow").clip
    start = dict(ZERO, left_shoulder_pitch_joint=-1.0)
    t_def = SafetyFilter().prepare(bow, start)[0].meta["approach_s"]
    slow = SafetyFilter(config=write_cfg(tmp_path, approach_speed_fraction=0.25))
    assert slow.prepare(bow, start)[0].meta["approach_s"] == pytest.approx(2 * t_def)


# ---------------------------------------------------------------- fail closed on a bad file
@pytest.mark.parametrize("change", [
    {"velocity_caps_rad_s": {"neck": -1.0}},
    {"velocity_caps_rad_s": {"neck": float("nan")}},
    {"velocity_caps_rad_s": {"tentacle": 1.0}},
    {"joint_limit_overrides": {"tail_joint": [None, 1.0]}},
    {"joint_limit_overrides": {"left_elbow_joint": [1.0, 0.5]}},
    {"approach_speed_fraction": 0.0},
    {"approach_speed_fraction": 1.5},
    {"default_velocity_cap_rad_s": 0},
])
def test_bad_config_rejected(tmp_path, change):
    from humanoid_safety.config import load_safety_config
    with pytest.raises(ValueError):
        load_safety_config(write_cfg(tmp_path, **change))


def test_missing_key_rejected(tmp_path):
    from humanoid_safety.config import load_safety_config
    d = yaml.safe_load(CFG.read_text())
    del d["velocity_caps_rad_s"]
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(ValueError):
        load_safety_config(p)


# ---------------------------------------------------------------- no hard-coded clamps left in code
GEOMETRY = {"R_UPPER", "R_FORE", "R_HAND", "TORSO", "HEAD", "PELVIS", "HAND_LENGTH"}   # capsule model, not clamps


@pytest.mark.parametrize("fname", ["trajectory_filter.py", "stream_gate.py", "safety_node.py"])
def test_no_numeric_clamp_constants_in_code(fname):
    tree = ast.parse((PKG / "humanoid_safety" / fname).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = {t.id for tgt in node.targets for t in ast.walk(tgt) if isinstance(t, ast.Name)}   # incl. a, b = ...
            if names & GEOMETRY or isinstance(node.value, ast.Call):   # e.g. QoSProfile(depth=1) is not a clamp
                continue
            nums = [c for c in ast.walk(node.value) if isinstance(c, ast.Constant) and isinstance(c.value, (int, float))
                    and not isinstance(c.value, bool)]
            assert not nums, f"{fname}: module-level numeric constant in {names} - put clamps in config/safety.yaml"
    src = (PKG / "humanoid_safety" / fname).read_text()
    assert "np.pi / 2" not in src and "return 2.0" not in src


def test_safety_node_has_config_parameter():
    src = (PKG / "humanoid_safety/safety_node.py").read_text()
    assert '"safety_config"' in src
