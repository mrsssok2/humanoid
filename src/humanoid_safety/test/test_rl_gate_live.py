"""RLGate for the LIVE ROS loop (tests committed 2026-12-02 BEFORE the code; INC-0067). The policy is the only thing that
keeps the MuJoCo G1 standing (on the PD hold alone it falls in ~1.5 s), so "hold a pose" is not a safe state for it.
Spec additions to humanoid_safety.rl_gate.RLGate (test_rl_gate.py stays valid):
  precedence: fallen -> stop (latched, this tick's target never applied) -> STAND-ONLY when not allowed or stopped ->
    stale -> clamp / rate limit.
  stand-only: a fresh (now - target_t <= stand_fresh_s) "stand" target passes, clamped and rate-limited as usual,
    status "stand"; while stopped it must also be stamped AFTER the stop. No fresh target -> "fallback" (PD hold, see
    test_rl_gate_stand_rules.py); a fresh track (or pre-stop) target holds: "stopped" if a stop is latched, else
    "blocked". Track targets never pass while not allowed.
  engaged: False until the gate has passed a target at least once (status ok / clamped / rate_limited / stand); holds,
    stale, blocked and fallen never engage it; reset() clears it. The safety node publishes no actuator command before.
"""
from __future__ import annotations

import pytest

LIM = {"left_knee_joint": (-0.1, 2.0), "left_shoulder_pitch_joint": (-1.0, 1.0)}
CAPS = {"left_knee_joint": 5.0, "left_shoulder_pitch_joint": 2.5}           # per tick at 50 Hz: 0.1 / 0.05 rad
M = {"left_knee_joint": 0.5, "left_shoulder_pitch_joint": 0.0}


def gate():
    from humanoid_safety.rl_gate import RLGate
    return RLGate(LIM, CAPS, rate_hz=50.0, stale_timeout_s=0.3)


def test_stand_passes_while_not_allowed_track_does_not():
    g = gate()
    c = g.step({"left_knee_joint": 0.55, "left_shoulder_pitch_joint": 0.0}, 1.0, "track", 1.0, M, False, False, False)
    assert c.status == "blocked" and c.q == M
    c = g.step({"left_knee_joint": 0.55, "left_shoulder_pitch_joint": 0.0}, 1.02, "stand", 1.02, M, False, False, False)
    assert c.status == "stand" and c.q["left_knee_joint"] == pytest.approx(0.55)
    c = g.step({"left_knee_joint": 3.0, "left_shoulder_pitch_joint": 0.0}, 1.04, "stand", 1.04, M, False, False, False)
    assert c.status == "stand" and c.q["left_knee_joint"] == pytest.approx(0.65)        # clamped + rate-limited
    c = g.step({"left_knee_joint": 0.7, "left_shoulder_pitch_joint": 0.0}, 0.5, "stand", 1.06, M, False, False, False)
    assert c.status == "fallback" and c.q["left_knee_joint"] == pytest.approx(0.65)     # stale stand: fallback hold


def test_stop_latches_even_when_not_allowed():
    g = gate()
    g.step({"left_knee_joint": 0.55, "left_shoulder_pitch_joint": 0.0}, 1.0, "stand", 1.0, M, False, False, False)
    c = g.step({"left_knee_joint": 0.6, "left_shoulder_pitch_joint": 0.0}, 1.02, "stand", 1.02, M, False, True, False)
    assert c.status == "stopped" and c.q["left_knee_joint"] == pytest.approx(0.55)      # never this tick's target
    c = g.step({"left_knee_joint": 0.6, "left_shoulder_pitch_joint": 0.0}, 1.01, "stand", 1.04, M, False, False, False)
    assert c.status == "stopped"                                                       # stamped before the stop
    c = g.step({"left_knee_joint": 0.6, "left_shoulder_pitch_joint": 0.0}, 1.04, "track", 1.04, M, True, False, False)
    assert c.status == "stopped"                                                       # track refused after a stop
    c = g.step({"left_knee_joint": 0.6, "left_shoulder_pitch_joint": 0.0}, 1.06, "stand", 1.06, M, False, False, False)
    assert c.status == "stand" and c.q["left_knee_joint"] == pytest.approx(0.6)


def test_engaged_only_after_a_pass():
    g = gate()
    assert g.engaged is False
    g.step(None, None, "stand", 1.0, M, True, False, False)                             # stale
    g.step({"left_knee_joint": 0.5}, 1.0, "track", 1.0, M, False, False, False)          # blocked
    g.step({"left_knee_joint": 0.5}, 1.0, "stand", 1.0, M, True, True, False)            # stopped
    assert g.engaged is False
    g2 = gate()
    g2.step({"left_knee_joint": 0.5}, 1.0, "track", 1.0, M, True, False, True)           # fallen
    assert g2.engaged is False
    c = g.step(dict(M), 1.02, "stand", 1.02, M, False, False, False)
    assert c.status == "stand" and g.engaged is True
    g.reset(M)
    assert g.engaged is False
    g.step(dict(M), 1.04, "track", 1.04, M, True, False, False)
    assert g.engaged is True
