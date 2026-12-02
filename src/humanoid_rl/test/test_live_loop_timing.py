"""Version A live loop timing + start-up (tests committed 2026-12-02 BEFORE the code; INC-0067, INC-0068).
Measured: timer-phased nodes delay the command 2 ticks (40 ms; DDS ~1 ms per hop), which raises in-process falls from
2/40 to 13/40; and the sim stepped before the policy's commands reached it (the G1 falls on the PD hold in ~1.5 s).
Design (user, 2026-12-02): the MuJoCo node runs freely on the WALL clock at the control rate and uses the latest command
(holding the last one); the policy runs whenever a new state arrives; the safety node gates each target as it arrives
and stays the only publisher of actuator commands; Gazebo is display only and never drives the RL loop's clock.
Spec humanoid_rl.runtime.mujoco_sim.SimDriver(sim, names):
  command(names, positions) -> bool: updates the held command for the named joints (others keep theirs); a command
    with a non-finite value is dropped whole (n_bad += 1, returns False)
  tick() -> bool: steps the sim with the held command, but NOT before the first accepted command (returns False and
    the sim time does not move): physics starts only when the policy's loop is closed.
Wiring (static; no rclpy on the host):
  mujoco_sim_node uses SimDriver; stage2_policy_node has no timer and runs _tick from _on_odom (the last of the three
    state messages the sim publishes per step), and tracks the operator only in camera mode (else stand);
  safety_node gates the RL target in _on_rl_target and latches a stop in _on_stop via _rl_gate_step, on its own
    monotonic wall clock (_rl_now), and publishes RL_ACTUATOR only once rl_gate.engaged;
  sim.launch.py runs mujoco_sim_node and stage2_policy_node with use_sim_time False.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
ROOT = Path(__file__).resolve().parents[3]
LIVE = ROOT / "src/humanoid_rl/humanoid_rl/live"
SAFETY = ROOT / "src/humanoid_safety/humanoid_safety/safety_node.py"


def driver():
    from humanoid_rl.runtime.mujoco_sim import MujocoSim, SimDriver
    src = (Path(__file__).parent / "test_mujoco_sim.py").read_text()
    tiny = src.split('TINY = """', 1)[1].split('"""', 1)[0]
    s = MujocoSim(mujoco.MjModel.from_xml_string(tiny))
    s.reset()
    return s, SimDriver(s, ["a_joint", "b_joint"])


def test_no_physics_before_the_first_command():
    s, d = driver()
    t0 = s.data.time
    for _ in range(5):
        assert d.tick() is False
    assert s.data.time == t0
    assert d.command(["b_joint"], [-0.5]) is True
    assert d.tick() is True and s.data.time == pytest.approx(t0 + 0.02)
    assert np.allclose(s.data.ctrl, [0.2, -0.5])                          # a_joint keeps the keyframe target
    assert d.tick() is True and np.allclose(s.data.ctrl, [0.2, -0.5])     # holds the last command


def test_non_finite_command_dropped_whole():
    s, d = driver()
    assert d.command(["a_joint", "b_joint"], [0.1, np.nan]) is False and d.n_bad == 1
    assert d.tick() is False                                              # still no accepted command
    d.command(["a_joint", "b_joint"], [0.1, 0.1])
    assert d.command(["a_joint", "b_joint"], [np.inf, 0.3]) is False and d.n_bad == 2
    d.tick()
    assert np.allclose(s.data.ctrl, [0.1, 0.1])


def _fn(path, name):
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.FunctionDef) and n.name == name:
            return ast.unparse(n)
    raise AssertionError(f"{name} not in {path.name}")


def test_policy_node_is_event_driven_and_camera_only():
    p = LIVE / "stage2_policy_node.py"
    assert "create_timer" not in p.read_text()
    assert "self._tick(" in _fn(p, "_on_odom")
    assert "'camera'" in _fn(p, "_reference") or '"camera"' in _fn(p, "_reference")


def test_sim_node_uses_the_driver():
    src = (LIVE / "mujoco_sim_node.py").read_text()
    assert "SimDriver(" in src and "self.sim.step(" not in src


def test_safety_node_gates_on_arrival_and_waits_for_engagement():
    assert "self._rl_gate_step(" in _fn(SAFETY, "_on_rl_target")
    on_stop = _fn(SAFETY, "_on_stop")
    assert "self._rl_gate_step(" in on_stop and "stop=True" in on_stop
    assert "self._rl_now()" in _fn(SAFETY, "_on_rl_target")
    assert "monotonic" in _fn(SAFETY, "_rl_now")
    step = _fn(SAFETY, "_rl_gate_step")
    assert "engaged" in step and "self.rl_pub.publish(" in step


def test_rl_nodes_on_the_wall_clock():
    src = (ROOT / "src/humanoid_bringup/launch/sim.launch.py").read_text()
    for node in ("mujoco_sim_node", "stage2_policy_node"):
        i = src.index(f'executable="{node}"')
        assert '"use_sim_time": False' in src[i:i + 300], node


def test_rl_nodes_start_after_all_controller_spawners():
    """INC-0070: the RL loop started while ros2_control was still spawning controllers; target pauses (115-344 ms)
    and a 332 ms safety-node stall fell in that window. The sim + policy nodes start only after EVERY spawner exited."""
    src = (ROOT / "src/humanoid_bringup/launch/sim.launch.py").read_text()
    assert "def _after_spawners" in src and "OnProcessExit(target_action=s, on_exit=_after_spawners)" in src
    assert 'acts.append(Node(package="humanoid_rl"' not in src             # never started directly
    i = src.index('executable="mujoco_sim_node"')
    assert "rl_nodes" in src[max(0, i - 300):i]
