"""Safety node load in version A (tests committed 2026-12-02 BEFORE the code; INC-0070). Profiled (cProfile, 60 s synthetic
session): the node spent its CPU in rclpy's executor, woken ~390 times / s by /joint_states (ros2_control, mock; ~190 / s
in Gazebo) plus teleop leg / base streams that RL mode never uses; at ~80-97 % of a core it stalled long enough for the
0.1 s stand-freshness watchdog to fire (RL gate FALLBACK) although the policy kept publishing.
Spec: with rl_stage2_live on, the safety node does NOT subscribe to /joint_states, /humanoid/legs/target or
/humanoid/base/pose_request (the RL gate and the display use the MuJoCo state; the neck uses /humanoid/teleop/target),
and a stop does not send the kinematic holds (upper / legs / base pose) - the RL display path handles the stop (it keeps
forwarding the measured MuJoCo state; the neck holds through its own gate). Nothing about the 0.1 s freshness or a cap
changes."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = (ROOT / "src/humanoid_safety/humanoid_safety/safety_node.py").read_text()
TREE = ast.parse(SRC)


def _parents():
    par = {}
    for n in ast.walk(TREE):
        for c in ast.iter_child_nodes(n):
            par[c] = n
    return par


def test_unused_high_rate_topics_not_subscribed_in_rl_mode():
    par = _parents()
    for topic in ("/joint_states", "/humanoid/legs/target", "/humanoid/base/pose_request"):
        calls = [n for n in ast.walk(TREE) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "create_subscription"
                 and len(n.args) >= 2 and isinstance(n.args[1], ast.Constant) and n.args[1].value == topic]
        assert calls, topic
        for c in calls:
            guards, n = [], c
            while n in par:
                n = par[n]
                if isinstance(n, ast.If):
                    guards.append(ast.unparse(n.test))
            assert any("not self.rl" in g for g in guards), (topic, guards)


def test_stop_skips_kinematic_holds_in_rl_mode():
    fn = next(n for n in ast.walk(TREE) if isinstance(n, ast.FunctionDef) and n.name == "_apply_stop")
    src = ast.unparse(fn)
    i_rl = src.find("if self.rl")
    assert i_rl >= 0
    for hold in ("self._hold_base_pose()", "self._hold_legs()", "self._hold()"):
        assert src.find(hold) > i_rl, hold
