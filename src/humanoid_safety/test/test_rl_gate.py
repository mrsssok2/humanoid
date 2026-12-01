"""RL policy gate (Gazebo integration version A; tests committed 2026-12-01 BEFORE the code). The stage-2 policy's 29
joint targets reach the actuators (version A: the MuJoCo sim node) ONLY through the safety node, via this gate.

Spec humanoid_safety.rl_gate (pure Python):
  rl_limits(cfg, model, joints) -> ({joint: (lo, hi)}, {joint: cap rad/s}): URDF limits tightened by safety.yaml
    (upper body: joint_limit_overrides; legs: legs.joint_limit_overrides); caps: legs.velocity_caps_rad_s for
    hip / knee / ankle joints, cfg.vcap(joint) otherwise. No clamp numbers in code.
  RLGate(limits, caps, rate_hz, stale_timeout_s)
    step(target, target_t, mode, now, measured, allowed, stop, fallen) -> RLCmd(q: {joint: rad}, status)
      mode: "track" (following the operator) or "stand" (the policy's answer to a stop)
      precedence (first match wins):
        fallen      -> "fallen": freeze at the MEASURED pose, latched (only reset() clears it)
        not allowed -> "blocked": hold (measured on the first call)
        stop        -> latch the stop at `now`; this tick's target is NEVER applied ("stopped"), whatever its mode
        stopped     -> only "stand" targets stamped AFTER the stop pass ("stand"); "track" -> "stopped" (hold)
        stale / missing target -> "stale": hold
        otherwise   -> clamp to limits ("clamped"), rate-limit to cap / rate_hz ("rate_limited"), else "ok"
    clear_stop(now): a mode message that arrives AFTER the stop's tick (arbiter rule) unlatches it.
    reset(measured): clears fallen / stop, holds measured.
"""
from __future__ import annotations

import pytest

from humanoid_common.kinematics import URDFModel
from humanoid_common.paths import G1PL_URDF
from humanoid_safety.config import load_safety_config

J = ["left_knee_joint", "left_shoulder_pitch_joint"]
LIM = {"left_knee_joint": (-0.1, 2.0), "left_shoulder_pitch_joint": (-1.0, 1.0)}
CAPS = {"left_knee_joint": 5.0, "left_shoulder_pitch_joint": 2.5}           # per tick at 50 Hz: 0.1 / 0.05 rad


def gate():
    from humanoid_safety.rl_gate import RLGate
    return RLGate(LIM, CAPS, rate_hz=50.0, stale_timeout_s=0.3)


M = {"left_knee_joint": 0.5, "left_shoulder_pitch_joint": 0.0}


def test_ok_clamped_rate_limited():
    g = gate()
    c = g.step({"left_knee_joint": 0.55, "left_shoulder_pitch_joint": 0.02}, 1.0, "track", 1.0, M, True, False, False)
    assert c.status == "ok" and c.q["left_knee_joint"] == pytest.approx(0.55)
    c = g.step({"left_knee_joint": 3.0, "left_shoulder_pitch_joint": 0.02}, 1.02, "track", 1.02, M, True, False, False)
    assert c.status == "clamped" and c.q["left_knee_joint"] == pytest.approx(0.65)   # clamped to 2.0, then +0.1 / tick
    c = g.step({"left_knee_joint": 0.65, "left_shoulder_pitch_joint": 0.5}, 1.04, "track", 1.04, M, True, False, False)
    assert c.status == "rate_limited" and c.q["left_shoulder_pitch_joint"] == pytest.approx(0.07)


def test_blocked_and_stale_hold():
    g = gate()
    c = g.step({"left_knee_joint": 1.0}, 1.0, "track", 1.0, M, False, False, False)
    assert c.status == "blocked" and c.q == M
    c = g.step({"left_knee_joint": 1.0, "left_shoulder_pitch_joint": 0.0}, 0.5, "track", 1.0, M, True, False, False)
    assert c.status == "stale" and c.q == M
    assert g.step(None, None, "track", 1.0, M, True, False, False).status == "stale"


def test_stop_always_wins():
    g = gate()
    g.step({"left_knee_joint": 0.6, "left_shoulder_pitch_joint": 0.0}, 1.0, "track", 1.0, M, True, False, False)
    held = {"left_knee_joint": 0.6, "left_shoulder_pitch_joint": 0.0}
    for mode in ("track", "stand"):                          # same tick as the stop: never applied, whatever the mode
        g2 = gate()
        g2.step(held, 1.0, "track", 1.0, M, True, False, False)
        c = g2.step({"left_knee_joint": 0.7, "left_shoulder_pitch_joint": 0.04}, 1.02, mode, 1.02, M, True, True, False)
        assert c.status == "stopped" and c.q == pytest.approx(held)
    c = g.step({"left_knee_joint": 0.7, "left_shoulder_pitch_joint": 0.0}, 1.02, "track", 1.02, M, True, True, False)
    assert c.status == "stopped"
    # after the stop: track targets keep being refused, even stamped later and without a new stop message
    c = g.step({"left_knee_joint": 0.7, "left_shoulder_pitch_joint": 0.0}, 1.04, "track", 1.04, M, True, False, False)
    assert c.status == "stopped" and c.q["left_knee_joint"] == pytest.approx(0.6)
    # a stand target stamped BEFORE the stop is refused; one stamped after it passes (rate-limited, clamped)
    assert g.step({"left_knee_joint": 0.5, "left_shoulder_pitch_joint": 0.0}, 1.0, "stand", 1.06, M, True, False,
                  False).status == "stopped"
    c = g.step({"left_knee_joint": 0.5, "left_shoulder_pitch_joint": 0.0}, 1.06, "stand", 1.06, M, True, False, False)
    assert c.status == "stand" and c.q["left_knee_joint"] == pytest.approx(0.5)
    g.clear_stop(1.08)
    c = g.step({"left_knee_joint": 0.55, "left_shoulder_pitch_joint": 0.0}, 1.08, "track", 1.08, M, True, False, False)
    assert c.status == "ok"


def test_fall_freezes_at_measured_and_latches():
    g = gate()
    g.step({"left_knee_joint": 0.6, "left_shoulder_pitch_joint": 0.0}, 1.0, "track", 1.0, M, True, False, False)
    fallen_pose = {"left_knee_joint": 1.2, "left_shoulder_pitch_joint": -0.3}
    c = g.step({"left_knee_joint": 0.6, "left_shoulder_pitch_joint": 0.0}, 1.02, "track", 1.02, fallen_pose, True, False, True)
    assert c.status == "fallen" and c.q == fallen_pose
    c = g.step({"left_knee_joint": 0.6, "left_shoulder_pitch_joint": 0.0}, 1.04, "stand", 1.04, M, True, False, False)
    assert c.status == "fallen" and c.q == fallen_pose                       # latched
    g.reset(M)
    assert g.step(dict(M), 1.06, "track", 1.06, M, True, False, False).status == "ok"


def test_rl_limits_from_safety_yaml():
    from humanoid_safety.rl_gate import rl_limits
    cfg, model = load_safety_config(), URDFModel(G1PL_URDF)
    names = ["left_knee_joint", "right_hip_pitch_joint", "left_ankle_roll_joint", "waist_yaw_joint",
             "left_shoulder_pitch_joint", "right_wrist_yaw_joint"]
    lim, caps = rl_limits(cfg, model, names)
    for n in names:
        lo, hi = lim[n]
        assert lo < hi and lo >= model.joints[n].lower - 1e-12 and hi <= model.joints[n].upper + 1e-12
        assert caps[n] > 0
    assert caps["left_knee_joint"] == next(v for g, v in cfg.leg_velocity_caps.items() if g in "left_knee_joint")
    assert caps["waist_yaw_joint"] == cfg.vcap("waist_yaw_joint")
