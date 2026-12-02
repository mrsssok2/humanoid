"""Gazebo integration version A, live policy loop (tests committed 2026-12-01 BEFORE the code; flag rl_stage2_live,
default off). MuJoCo runs the physics on the STOCK G1; Gazebo only displays; the G1+ neck is moved kinematically.

Spec humanoid_rl.runtime.stage2_policy (numpy):
  Stage2Policy(weights, biases, activation, obs_mean, obs_std, default_pose, lo, hi, action_scale=0.5,
               residual_scale=0.25) / Stage2Policy.from_json(path, default_pose, lo, hi)
    act(obs) -> (29,) in [-1, 1] (tanh of the MLP, as rl_eval_stage2.py)
    targets(a, ref_upper) -> (q29, leg_act): legs = clip(default + action_scale * a[:12], lo, hi); upper =
      clip(clip(ref_upper, lo, hi) + residual_scale * a[12:], lo, hi); leg_act = (legs - default) / action_scale (the
      env's clipped leg action, the one Playground records as last_act)
  LivePolicyLoop(policy, builder, max_tilt_rad=1.0, min_pelvis_z=0.45)
    tick(state, pelvis_z, ref, stop) -> LoopOut(q: (29,), mode, status)
      fallen (tilt from the gravity vector > max_tilt_rad or pelvis_z < min_pelvis_z; latched) -> mode "off",
        q = measured state.q, the policy is not called
      stop (latched until clear_stop()) or ref None -> the reference is the stand frame, mode "stand"
      otherwise -> the operator's reference, mode "track"
    obs history (Playground order): the obs for action k carries the LEG action of k-2 and the UPPER action of k-1.
Spec humanoid_rl.live (ROS wiring; rclpy only in *_node.py):
  topics.py: RL_TARGET = "/humanoid/rl/target" (policy -> safety node), RL_ACTUATOR = "/humanoid/rl/actuator_cmd"
    (safety node -> MuJoCo sim), RL_STATUS = "/humanoid/rl/status"
  stage2_policy_node.py publishes ONLY RL_TARGET and RL_STATUS; the safety node is the only publisher of RL_ACTUATOR
  caption.py: CAPTION names the physics (MuJoCo, stock G1), the renderer (Gazebo) and the kinematic G1+ neck.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
D = np.linspace(-0.3, 0.3, 29)
LO, HI = np.full(29, -1.0), np.full(29, 1.0)


def tiny_policy(bias):
    from humanoid_rl.runtime.stage2_policy import Stage2Policy
    W = [np.zeros((195, 29)).tolist()]
    return Stage2Policy(W, [list(bias)], "swish", np.zeros(195), np.ones(195), D, LO, HI)


def test_act_and_targets():
    p = tiny_policy(np.full(29, 10.0))
    a = p.act(np.zeros(195))
    assert a.shape == (29,) and np.allclose(a, np.tanh(10.0))
    a = np.concatenate([np.full(12, 1.0), np.full(17, -1.0)])
    q, leg = p.targets(a, np.full(17, 0.95))
    assert np.allclose(q[:12], np.clip(D[:12] + 0.5, -1, 1))
    assert np.allclose(q[12:], 0.95 - 0.25)
    assert np.allclose(leg, (np.clip(D[:12] + 0.5, -1, 1) - D[:12]) / 0.5)          # clipped action, as the env


def _state(tilt=0.0):
    from humanoid_rl.runtime.live_obs import RobotState
    g = np.array([np.sin(tilt), 0.0, -np.cos(tilt)])
    return RobotState(q=D.copy(), qd=np.zeros(29), linvel=np.zeros(3), gyro=np.zeros(3), gravity=g)


def _loop(policy=None):
    from humanoid_rl.runtime.live_obs import LiveObsBuilder
    from humanoid_rl.runtime.stage2_policy import LivePolicyLoop
    return LivePolicyLoop(policy or tiny_policy(np.zeros(29)), LiveObsBuilder(D, ramp_s=0.02))


def _ref(v=0.4):
    from humanoid_rl.runtime.live_obs import RefFrame
    return RefFrame(q=D + 0.1, root_vel=np.array([v, 0, 0]), height=0.0, yaw_rate=0.0)


def test_stop_always_wins_and_holds_the_stand():
    from humanoid_rl.runtime import obs_layout as L
    s = L.slices(L.STAGE2)
    loop = _loop()
    out = loop.tick(_state(), 0.78, _ref(), stop=False)
    assert out.mode == "track"
    out = loop.tick(_state(), 0.78, _ref(), stop=True)                # stop + a reference in the same tick
    assert out.mode == "stand"
    o = loop.last_obs
    assert np.allclose(o[s["ref_root_vel"]], 0) and np.allclose(o[s["ref_frames"]].reshape(3, 29)[0], 0)
    out = loop.tick(_state(), 0.78, _ref(), stop=False)               # latched: no new stop needed
    assert out.mode == "stand"
    loop.clear_stop()
    assert loop.tick(_state(), 0.78, _ref(), stop=False).mode == "track"
    assert loop.tick(_state(), 0.78, None, stop=False).mode == "stand"            # no operator -> stand


def test_fall_switches_the_policy_off():
    calls = []

    class Spy:
        def __init__(self, p):
            self.p = p

        def act(self, obs):
            calls.append(1)
            return self.p.act(obs)

        def targets(self, a, ref_upper):
            return self.p.targets(a, ref_upper)

    loop = _loop(Spy(tiny_policy(np.zeros(29))))
    loop.tick(_state(), 0.78, _ref(), stop=False)
    n = len(calls)
    st = _state(tilt=1.3)
    out = loop.tick(st, 0.78, _ref(), stop=False)
    assert out.mode == "off" and out.status == "fallen" and np.allclose(out.q, st.q) and len(calls) == n
    assert loop.tick(_state(), 0.78, _ref(), stop=False).mode == "off"           # latched
    assert loop.tick(_state(), 0.30, _ref(), stop=False).mode == "off"
    loop2 = _loop()
    assert loop2.tick(_state(), 0.30, _ref(), stop=False).status == "fallen"      # pelvis too low


def test_obs_history_matches_playground_order():
    from humanoid_rl.runtime import obs_layout as L
    s = L.slices(L.STAGE2)
    seq = [np.full(29, 0.1), np.full(29, -0.2), np.full(29, 0.3), np.full(29, 0.0)]

    class Seq:
        def __init__(self):
            self.p, self.k = tiny_policy(np.zeros(29)), 0

        def act(self, obs):
            a = seq[self.k]
            self.k += 1
            return a

        def targets(self, a, ref_upper):
            return self.p.targets(a, ref_upper)

    loop = _loop(Seq())
    obs = []
    for _ in range(4):
        loop.tick(_state(), 0.78, _ref(), stop=False)
        obs.append(loop.last_obs.copy())
    # obs for action 2 (third tick): leg action of 0, upper action of 1
    assert np.allclose(obs[2][s["last_leg_act"]], 0.1) and np.allclose(obs[2][s["last_upper"]], -0.2)
    assert np.allclose(obs[3][s["last_leg_act"]], -0.2) and np.allclose(obs[3][s["last_upper"]], 0.3)
    assert np.allclose(obs[0][s["last_leg_act"]], 0) and np.allclose(obs[0][s["last_upper"]], 0)


# ------------------------------------------------------------------ ROS wiring (static: no rclpy on the host)
LIVE = ROOT / "src/humanoid_rl/humanoid_rl/live"


def _publisher_topics(path):
    tree = ast.parse(path.read_text())
    consts = {}
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "create_publisher" and len(node.args) >= 2:
            t = node.args[1]
            out.append(t.value if isinstance(t, ast.Constant) else ast.unparse(t))
    return out, consts


def test_policy_node_publishes_only_to_the_safety_node():
    from humanoid_rl.live import topics as T
    assert (T.RL_TARGET, T.RL_ACTUATOR, T.RL_STATUS) == ("/humanoid/rl/target", "/humanoid/rl/actuator_cmd",
                                                        "/humanoid/rl/status")
    pubs, _ = _publisher_topics(LIVE / "stage2_policy_node.py")
    assert sorted(pubs) == sorted(["T.RL_TARGET", "T.RL_STATUS"]), pubs
    src = (LIVE / "stage2_policy_node.py").read_text()
    assert "joint_trajectory" not in src and "RL_ACTUATOR" not in src and "actuator_cmd" not in src


def test_safety_node_is_the_only_publisher_of_actuator_commands():
    hits = []
    for p in (ROOT / "src").rglob("*.py"):
        if "/test/" in str(p):
            continue
        txt = p.read_text()
        if "create_publisher" not in txt:
            continue
        pubs, _ = _publisher_topics(p)                  # the topic argument of each create_publisher call
        if any("RL_ACTUATOR" in t or "/humanoid/rl/actuator_cmd" in t for t in pubs):
            hits.append(p.relative_to(ROOT).as_posix())
    assert hits == ["src/humanoid_safety/humanoid_safety/safety_node.py"], hits
    sn = (ROOT / "src/humanoid_safety/humanoid_safety/safety_node.py").read_text()
    assert "RLGate" in sn and "rl_stage2_live" in sn


def test_flag_default_off_and_checked():
    flags = yaml.safe_load((ROOT / "config/features.yaml").read_text())
    assert flags["rl_stage2_live"] is False
    assert 'enabled("rl_stage2_live")' in (LIVE / "stage2_policy_node.py").read_text()


def test_caption_is_honest():
    from humanoid_rl.live.caption import CAPTION
    for s in ("physics: MuJoCo", "stock G1", "rendering: Gazebo", "G1+ neck", "kinematic"):
        assert s in CAPTION
