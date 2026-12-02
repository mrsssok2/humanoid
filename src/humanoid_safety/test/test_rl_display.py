"""Version A display path (tests committed 2026-12-02 BEFORE the code; flag rl_stage2_live, default off). Gazebo only
RENDERS: the safety node forwards the MEASURED MuJoCo state to the Gazebo controllers / base pose, plus the G1+ neck
(not simulated) moved kinematically from the operator's target through its own RLGate (limits / caps, stop wins).

Spec humanoid_safety.rl_display (pure Python):
  CAPTION (moved here from humanoid_rl.live.caption, which re-exports it); DISPLAY_CAPTION = "/humanoid/display/caption"
  RLDisplay(upper_names, leg_names, neck_names, neck_limits, neck_caps, rate_hz, stale_timeout_s)
    step(sim_q, sim_pose, neck_target, neck_t, now, stop) -> DisplayOut(upper, legs, pose, status)
      sim_q None or missing a joint, or sim_pose None -> status "no_sim", upper / legs / pose None (send nothing)
      upper = {non-neck upper joint: sim_q} + {neck: neck gate output}; legs = {leg: sim_q}; pose = sim_pose unchanged
        (position + FULL orientation quaternion w, x, y, z: pitch is shown too)
      neck: RLGate step with mode "track", allowed True, the tick's stop; no neck target -> holds (starts at 0)
    clear_stop(now) -> the neck gate's clear_stop
Safety node (static): with rl_stage2_live on it uses RLDisplay, subscribes RL_SIM_ODOM, publishes CAPTION latched on
  DISPLAY_CAPTION. kinematic_base_node uses the pose_cmd's full quaternion when rl_stage2_live is on.
"""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
UP = ["waist_yaw_joint", "left_elbow_joint", "neck_yaw_joint", "neck_pitch_joint"]
LEGS = ["left_knee_joint", "right_knee_joint"]
NECK = ["neck_yaw_joint", "neck_pitch_joint"]
NLIM = {"neck_yaw_joint": (-0.5, 0.5), "neck_pitch_joint": (-0.3, 0.3)}
NCAP = {"neck_yaw_joint": 2.5, "neck_pitch_joint": 2.5}            # 0.05 rad per tick at 50 Hz
SQ = {"waist_yaw_joint": 0.1, "left_elbow_joint": 0.9, "left_knee_joint": 0.4, "right_knee_joint": 0.5}
POSE = ((0.1, 0.2, 0.78), (0.99, 0.0, 0.1411, 0.0))


def disp():
    from humanoid_safety.rl_display import RLDisplay
    return RLDisplay(UP, LEGS, NECK, NLIM, NCAP, 50.0, 0.3)


def test_forwards_measured_state_and_full_pose():
    d = disp()
    o = d.step(SQ, POSE, None, None, 1.0, False)
    assert o.status == "ok"
    assert o.legs == {"left_knee_joint": 0.4, "right_knee_joint": 0.5}
    assert o.upper["waist_yaw_joint"] == 0.1 and o.upper["left_elbow_joint"] == 0.9
    assert o.upper["neck_yaw_joint"] == 0.0 and o.upper["neck_pitch_joint"] == 0.0
    assert o.pose == POSE


def test_no_sim_sends_nothing():
    d = disp()
    for q, p in ((None, POSE), ({"left_knee_joint": 0.4}, POSE), (SQ, None)):
        o = d.step(q, p, None, None, 1.0, False)
        assert o.status == "no_sim" and o.upper is None and o.legs is None and o.pose is None


def test_neck_gated_and_stop_wins():
    d = disp()
    o = d.step(SQ, POSE, {"neck_yaw_joint": 2.0, "neck_pitch_joint": -0.01}, 1.0, 1.0, False)
    assert o.upper["neck_yaw_joint"] == pytest.approx(0.05) and o.upper["neck_pitch_joint"] == pytest.approx(-0.01)
    o = d.step(SQ, POSE, {"neck_yaw_joint": 2.0, "neck_pitch_joint": -0.01}, 1.02, 1.02, True)       # stop: hold
    assert o.upper["neck_yaw_joint"] == pytest.approx(0.05)
    o = d.step(SQ, POSE, {"neck_yaw_joint": 2.0, "neck_pitch_joint": 0.0}, 1.04, 1.04, False)        # still latched
    assert o.upper["neck_yaw_joint"] == pytest.approx(0.05)
    d.clear_stop(1.06)
    o = d.step(SQ, POSE, {"neck_yaw_joint": 2.0, "neck_pitch_joint": 0.0}, 1.06, 1.06, False)
    assert o.upper["neck_yaw_joint"] == pytest.approx(0.10)


def test_caption_moved_and_reexported():
    from humanoid_rl.live.caption import CAPTION as C2
    from humanoid_safety.rl_display import CAPTION, DISPLAY_CAPTION
    assert CAPTION == C2 and DISPLAY_CAPTION == "/humanoid/display/caption"


def test_wiring_static():
    sn = (ROOT / "src/humanoid_safety/humanoid_safety/safety_node.py").read_text()
    for s in ("RLDisplay", "RL_SIM_ODOM", "DISPLAY_CAPTION", "CAPTION"):
        assert s in sn
    kb = (ROOT / "src/humanoid_control/humanoid_control/kinematic_base_node.py").read_text()
    assert 'enabled("rl_stage2_live")' in kb or "rl_stage2_live" in kb
