"""Held-out tests (committed before the code): the safety gate for the KINEMATIC leg animation (flag walk_leg_animation).

Spec:
  safety.yaml gets  legs: {velocity_caps_rad_s: {hip, knee, ankle}, stale_timeout_s}  (> 0, finite; missing / bad ->
  ValueError). SafetyConfig.leg_velocity_caps = {hip, knee, ankle}, .leg_stale_timeout_s.
  humanoid_safety.leg_gate.LegGate(cfg, limits={joint: (lo, hi)} (URDF), rate_hz)
    .step(target {joint: q} | None, target_t, now, measured {joint: q}, allowed) -> LegCmd(q {LEG_JOINTS: rad}, status)
    first call starts from `measured` (no jump).
    blocked  allowed False (stop / mode != camera / flag off)    -> q = hold (last command), never moves
    stale    no target or older than stale_timeout_s               -> hold
    clamped  target outside the URDF limits                        -> limited to them
    rate_limited  per joint |q - last| <= cap(group) / rate_hz     (group = hip | knee | ankle substring)
    ok
  safety_node: subscribes /humanoid/legs/target, ONLY publisher to /leg_trajectory_controller/joint_trajectory,
  holds the legs in _apply_stop (_hold_legs), flag walk_leg_animation. No numeric clamp constants in leg_gate.py.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
import yaml

from humanoid_common.joints import LEG_JOINTS
from humanoid_common.kinematics import URDFModel
from humanoid_common.paths import G1PL_URDF
from humanoid_safety.config import load_safety_config
from humanoid_safety.leg_gate import LegGate

PKG = Path(__file__).resolve().parents[1]
CFG = PKG / "config/safety.yaml"
M = URDFModel(G1PL_URDF)
LIM = {n: (M.joints[n].lower, M.joints[n].upper) for n in LEG_JOINTS}
ZERO = dict.fromkeys(LEG_JOINTS, 0.0)
RATE = 50.0


@pytest.fixture(scope="module")
def cfg():
    return load_safety_config()


def cap(cfg, n):
    return next(v for g, v in cfg.leg_velocity_caps.items() if g in n)


def test_config(cfg):
    d = yaml.safe_load(CFG.read_text())["legs"]
    assert cfg.leg_velocity_caps == pytest.approx(d["velocity_caps_rad_s"])
    assert set(cfg.leg_velocity_caps) == {"hip", "knee", "ankle"}
    assert cfg.leg_stale_timeout_s == pytest.approx(d["stale_timeout_s"])


@pytest.mark.parametrize("change", [{"hip": 0}, {"knee": -1}, {"ankle": float("nan")}])
def test_bad_config(tmp_path, change):
    d = yaml.safe_load(CFG.read_text())
    d["legs"]["velocity_caps_rad_s"].update(change)
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(ValueError):
        load_safety_config(p)


def test_missing_legs_section(tmp_path):
    d = yaml.safe_load(CFG.read_text())
    del d["legs"]
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(ValueError):
        load_safety_config(p)


def test_ok_small_step(cfg):
    g = LegGate(cfg, LIM, RATE)
    tgt = {**ZERO, "left_knee_joint": 0.01}
    out = g.step(tgt, 1.0, 1.0, ZERO, True)
    assert out.status == "ok" and out.q["left_knee_joint"] == pytest.approx(0.01)


def test_rate_limited(cfg):
    g = LegGate(cfg, LIM, RATE)
    out = g.step({**ZERO, "left_hip_pitch_joint": -1.0}, 1.0, 1.0, ZERO, True)
    assert out.status == "rate_limited"
    assert out.q["left_hip_pitch_joint"] == pytest.approx(-cap(cfg, "left_hip_pitch_joint") / RATE)


def test_clamped_to_urdf(cfg):
    g = LegGate(cfg, LIM, RATE)
    q = dict(ZERO)
    for k in range(2000):
        out = g.step({**ZERO, "left_knee_joint": 9.0, "left_ankle_roll_joint": -9.0}, k / RATE, k / RATE, q, True)
        q = out.q
    assert q["left_knee_joint"] == pytest.approx(LIM["left_knee_joint"][1])
    assert q["left_ankle_roll_joint"] == pytest.approx(LIM["left_ankle_roll_joint"][0])


def test_blocked_holds(cfg):
    g = LegGate(cfg, LIM, RATE)
    meas = {**ZERO, "left_knee_joint": 0.3}
    out = g.step({**ZERO, "left_knee_joint": 1.0}, 1.0, 1.0, meas, False)
    assert out.status == "blocked" and out.q == meas
    out = g.step({**ZERO, "left_knee_joint": 1.0}, 1.02, 1.02, ZERO, False)
    assert out.q == meas                                       # still the held command, not the new measurement


def test_stale_holds(cfg):
    g = LegGate(cfg, LIM, RATE)
    q1 = g.step({**ZERO, "left_knee_joint": 0.01}, 1.0, 1.0, ZERO, True).q
    out = g.step({**ZERO, "left_knee_joint": 0.5}, 1.0, 1.0 + cfg.leg_stale_timeout_s * 2, ZERO, True)
    assert out.status == "stale" and out.q == q1
    assert g.step(None, None, 2.0, ZERO, True).status == "stale"


def test_no_numeric_constants():
    tree = ast.parse((PKG / "humanoid_safety/leg_gate.py").read_text())
    nums = [c.value for c in ast.walk(tree) if isinstance(c, ast.Constant) and isinstance(c.value, (int, float))
            and not isinstance(c.value, bool) and c.value not in (0, 0.0, 1, 1.0, -1)]
    assert not nums, nums


def test_safety_node_owns_leg_controller():
    src = (PKG / "humanoid_safety/safety_node.py").read_text()
    assert "/humanoid/legs/target" in src and "LegGate" in src and "walk_leg_animation" in src
    stop = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "_apply_stop")
    assert "_hold_legs" in ast.unparse(stop)
    root = PKG.parents[1]
    pubs = [p.name for p in root.glob("src/humanoid_*/humanoid_*/**/*.py")
            if "/leg_trajectory_controller/joint_trajectory" in p.read_text() and "create_publisher" in p.read_text()]
    assert pubs == ["safety_node.py"], pubs


# ---------------------------------------------------------------- added (held-out, before the code) for camera_full_body
def test_leg_limit_overrides_tighten_urdf(cfg):
    """safety.yaml legs.joint_limit_overrides {joint: [lo|null, hi|null]} (tighten only); leg_limits(cfg, model)
    -> URDF limits intersected with them; overrides cover at least the hip pitch and knee joints."""
    from humanoid_safety.leg_gate import leg_limits
    d = yaml.safe_load(CFG.read_text())["legs"]["joint_limit_overrides"]
    assert {"left_hip_pitch_joint", "right_hip_pitch_joint", "left_knee_joint", "right_knee_joint"} <= set(d)
    lim = leg_limits(cfg, M)
    for n in LEG_JOINTS:
        lo, hi = lim[n]
        assert lo >= LIM[n][0] - 1e-12 and hi <= LIM[n][1] + 1e-12
        if n in d:
            olo, ohi = d[n]
            assert (olo is None or lo == pytest.approx(max(olo, LIM[n][0]))) and (ohi is None or hi == pytest.approx(min(ohi, LIM[n][1])))
    assert lim["left_knee_joint"][1] < LIM["left_knee_joint"][1]


def test_full_body_flag_enables_leg_gate_in_node():
    src = (PKG / "humanoid_safety/safety_node.py").read_text()
    assert "camera_full_body" in src and "leg_limits(" in src


def test_freeze_on_stop_holds_the_measured_pose(cfg):
    """Held-out (before the fix): Gazebo full-body check 2026-11-28, stop_legs_hold FAIL. After /humanoid/stop the
    knee kept moving 0.32 -> 0.72 rad for ~1 s: the gate held its last COMMAND while the measured leg lagged 0.4 rad
    behind. Spec: LegGate.freeze(measured) makes the held pose the MEASURED one (like the arms' stop); later blocked
    / stale steps return it; the safety node calls it in _hold_legs."""
    g = LegGate(cfg, LIM, RATE)
    q = dict(ZERO)
    for k in range(20):
        q = g.step({**ZERO, "left_knee_joint": 1.5}, k / RATE, k / RATE, ZERO, True).q
    assert q["left_knee_joint"] > 0.5
    meas = {**ZERO, "left_knee_joint": 0.32}
    g.freeze(meas)
    out = g.step({**ZERO, "left_knee_joint": 1.5}, 1.0, 1.0, ZERO, False)
    assert out.status == "blocked" and out.q["left_knee_joint"] == pytest.approx(0.32)
    src = (PKG / "humanoid_safety/safety_node.py").read_text()
    hold = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "_hold_legs")
    assert "freeze(" in ast.unparse(hold)
