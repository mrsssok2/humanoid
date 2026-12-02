"""Stand-only gate rule: the user's conditions (2026-12-02; tests committed BEFORE the code).
(a) stand targets pass every joint limit and speed cap from safety.yaml (nothing loosened);
(b) stand targets must be FRESH: with no target for more than stand_fresh_s (safety node param rl_stand_fresh_s = 0.1 s)
    the gate goes to the FALLBACK = PD hold at the last command it passed (status "fallback"; fallback_events counts
    each entry, the safety node logs it); the policy reporting fallen -> "fallen" (freeze at the measured pose);
    WRITTEN DOWN: on the stock G1 the PD hold does not keep it up (falls in ~1.5 s, INC-0067): a stop relies on the
    policy to stay upright.
(c) stand comes from the policy's own stand frame (zero reference), never from operator data: LivePolicyLoop's output
    in stand mode does not depend on the operator reference passed in; the policy node tracks only in camera mode;
(d) stop latches; tracking needs an explicit release (clear_stop, called by the safety node only for a mode message
    after the stop) - track targets are refused however long they keep coming.
Spec: RLGate(limits, caps, rate_hz, stale_timeout_s, stand_fresh_s=None) (None -> stale_timeout_s)."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
LIM = {"left_knee_joint": (-0.1, 2.0), "left_shoulder_pitch_joint": (-1.0, 1.0)}
CAPS = {"left_knee_joint": 5.0, "left_shoulder_pitch_joint": 2.5}           # per tick at 50 Hz: 0.1 / 0.05 rad
M = {"left_knee_joint": 0.5, "left_shoulder_pitch_joint": 0.0}


def gate():
    from humanoid_safety.rl_gate import RLGate
    return RLGate(LIM, CAPS, rate_hz=50.0, stale_timeout_s=0.3, stand_fresh_s=0.1)


def test_a_stand_obeys_limits_and_caps():
    g = gate()
    prev = dict(M)
    g.reset(M)
    for k in range(40):
        t = 1.0 + 0.02 * k
        c = g.step({"left_knee_joint": 5.0, "left_shoulder_pitch_joint": -3.0}, t, "stand", t, M, False, False, False)
        assert c.status == "stand"
        for n, (lo, hi) in LIM.items():
            assert lo - 1e-12 <= c.q[n] <= hi + 1e-12
            assert abs(c.q[n] - prev[n]) <= CAPS[n] / 50.0 + 1e-12
        prev = dict(c.q)
    assert c.q["left_knee_joint"] == pytest.approx(2.0) and c.q["left_shoulder_pitch_joint"] == pytest.approx(-1.0)


def test_b_stale_stand_goes_to_fallback_once():
    g = gate()
    c = g.step({"left_knee_joint": 0.55, "left_shoulder_pitch_joint": 0.0}, 1.0, "stand", 1.0, M, False, False, False)
    assert c.status == "stand"
    assert g.step({"left_knee_joint": 0.6, "left_shoulder_pitch_joint": 0.0}, 1.0, "stand", 1.08, M, False, False,
                  False).status == "stand"                                         # 80 ms old: still fresh
    for now in (1.12, 1.14, 1.2):                                                  # > 100 ms: fallback, PD hold
        c = g.step({"left_knee_joint": 0.7, "left_shoulder_pitch_joint": 0.0}, 1.0, "stand", now, M, False, False, False)
        assert c.status == "fallback" and c.q["left_knee_joint"] == pytest.approx(0.6)
    c = g.step(None, None, "stand", 1.3, M, False, False, False)
    assert c.status == "fallback"
    assert g.fallback_events == 1                                                  # one entry, logged once
    c = g.step({"left_knee_joint": 0.6, "left_shoulder_pitch_joint": 0.0}, 1.32, "stand", 1.32, M, False, False, False)
    assert c.status == "stand"                                                     # fresh again
    g.step(None, None, "stand", 1.5, M, False, False, False)
    assert g.fallback_events == 2
    fallen = {"left_knee_joint": 1.1, "left_shoulder_pitch_joint": 0.2}
    c = g.step({"left_knee_joint": 0.6, "left_shoulder_pitch_joint": 0.0}, 1.52, "stand", 1.52, fallen, False, False, True)
    assert c.status == "fallen" and c.q == fallen


def test_b_fallback_also_after_a_stop():
    g = gate()
    g.step({"left_knee_joint": 0.55, "left_shoulder_pitch_joint": 0.0}, 1.0, "track", 1.0, M, True, False, False)
    g.step({"left_knee_joint": 0.55, "left_shoulder_pitch_joint": 0.0}, 1.02, "track", 1.02, M, True, True, False)
    assert g.step(None, None, "stand", 1.2, M, True, False, False).status == "fallback"


def test_c_stand_output_ignores_operator_data():
    from humanoid_rl.runtime.live_obs import LiveObsBuilder, RefFrame, RobotState
    from humanoid_rl.runtime.stage2_policy import LivePolicyLoop, Stage2Policy
    D = np.linspace(-0.3, 0.3, 29)
    rng = np.random.default_rng(0)
    W = [rng.normal(scale=0.05, size=(195, 29)).tolist()]
    pol = Stage2Policy(W, [[0.0] * 29], "swish", np.zeros(195), np.ones(195), D, np.full(29, -1.0), np.full(29, 1.0))
    st = RobotState(q=D.copy(), qd=np.zeros(29), linvel=np.zeros(3), gyro=np.zeros(3), gravity=np.array([0, 0, -1.0]))
    outs = []
    for ref in (RefFrame(q=D + 0.3, root_vel=np.array([0.5, 0.2, 0]), height=0.1, yaw_rate=0.4),
                RefFrame(q=D - 0.2, root_vel=np.array([-0.3, 0, 0]), height=-0.1, yaw_rate=-0.4), None):
        loop = LivePolicyLoop(pol, LiveObsBuilder(D, ramp_s=0.02))
        o = [loop.tick(st, 0.78, ref, stop=True)]
        o += [loop.tick(st, 0.78, ref, stop=False) for _ in range(3)]
        assert all(x.mode == "stand" for x in o)
        outs.append(np.array([x.q for x in o]))
    assert np.allclose(outs[0], outs[2]) and np.allclose(outs[1], outs[2])


def test_d_stop_latches_until_explicit_release():
    g = gate()
    g.step({"left_knee_joint": 0.55, "left_shoulder_pitch_joint": 0.0}, 1.0, "track", 1.0, M, True, False, False)
    g.step({"left_knee_joint": 0.6, "left_shoulder_pitch_joint": 0.0}, 1.02, "track", 1.02, M, True, True, False)
    for k in range(200):                                                           # 4 s of fresh track targets
        t = 1.04 + 0.02 * k
        c = g.step({"left_knee_joint": 0.6, "left_shoulder_pitch_joint": 0.0}, t, "track", t, M, True, False, False)
        assert c.status == "stopped" and c.q["left_knee_joint"] == pytest.approx(0.55)
    g.clear_stop(5.1)
    assert g.step({"left_knee_joint": 0.6, "left_shoulder_pitch_joint": 0.0}, 5.12, "track", 5.12, M, True, False,
                  False).status == "ok"


def test_d_safety_node_releases_only_on_a_mode_message():
    src = (ROOT / "src/humanoid_safety/humanoid_safety/safety_node.py").read_text()
    calls = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call)
             and ast.unparse(n.func) in ("self.rl_gate.clear_stop", "self.rl_gate.reset")]
    assert len(calls) == 1 and ast.unparse(calls[0].func) == "self.rl_gate.clear_stop"
    i = src.index("self.rl_gate.clear_stop(")
    assert "if d.mode is not None:" in src[max(0, i - 300):i]


def test_b_safety_node_watchdog_on_the_wall_clock_and_logs_fallback():
    src = (ROOT / "src/humanoid_safety/humanoid_safety/safety_node.py").read_text()
    assert "rl_stand_fresh_s" in src and "STEADY_TIME" in src and "fallback_events" in src
