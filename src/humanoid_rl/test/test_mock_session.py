"""Version A mock live session runner (tests committed 2026-12-02 BEFORE the code; thresholds live_mock_thresholds.yaml
pre-registered in 9f4e9cf). In-process, no ROS: reference frames -> LivePolicyLoop -> RLGate -> sim, as the live nodes.

Spec humanoid_rl.live.mock_session (pure; sim = anything with state() -> SimState and step(targets)):
  run_segment(sim, loop, gate, names, frames, limits, caps, rate_hz=50.0, n_steps=None, stop_at=None, default=None,
              still_qd=None)
      -> SegOut(steps, n_ref, fell, completion, violations, track_after_stop, settle_s, gate_counts, lat_ms, xy, qs)
    tick k: state = sim.state(); ref = frames[k] if k < len(frames) else None; stop = (k == stop_at)
      out = loop.tick(state, state.pelvis_z, ref, stop); cmd = gate.step(target, t, out.mode, t, measured, True, stop,
      out.mode == "off"); sim.step(cmd in `names` order). The gate starts from the measured pose (gate.reset).
    n_steps default len(frames); a fall ends the segment. completion = steps survived / n_ref (1.0 when no fall).
    violations: commands outside `limits` or a step above caps / rate_hz + 1e-9 (from the previous command)
    track_after_stop: ticks after the stop whose gate status is ok / clamped / rate_limited with mode "track"
    settle_s: seconds from the stop until all joints are within 0.05 rad of `default` (the reference pose: the script
      passes the policy's stand pose from the DEV 20 s stand test) AND, when still_qd is given, every |qd| <= still_qd
      (None: never / no stop). Test fix 2026-12-02 (user decision): reference = the policy's own stand pose + still.
    qs: the measured joint positions of every tick (the script takes the stand pose from the stand run's last 1 s)
  check(th, gated, ungated, stand, stops, lat_ms, violations) -> {name: {"pass", "value"}} + "verdict" (MOCK PASS | FAIL)
    gated / ungated: {category: mean completion}; stand: (falls, drift_m); stops: [SegOut]
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

NAMES = ["a", "b"]
LIM = {"a": (-1.0, 1.0), "b": (-1.0, 1.0)}
CAP = {"a": 5.0, "b": 5.0}                                      # 0.1 rad / tick at 50 Hz


@dataclass
class St:
    q: np.ndarray
    qd: np.ndarray
    linvel: np.ndarray
    gyro: np.ndarray
    gravity: np.ndarray
    quat: np.ndarray
    pelvis_z: float
    t: float
    xy: np.ndarray = None


class FakeSim:
    """Joints jump to the command; falls (pelvis_z 0.2) at fall_at."""
    def __init__(self, fall_at=None):
        self.q, self.k, self.fall_at, self.cmds = np.zeros(2), 0, fall_at, []

    def state(self):
        z = 0.2 if (self.fall_at is not None and self.k >= self.fall_at) else 0.78
        return St(self.q.copy(), np.zeros(2), np.zeros(3), np.zeros(3), np.array([0, 0, -1.0]), np.array([1.0, 0, 0, 0]),
                  z, self.k * 0.02, np.zeros(2))

    def step(self, u):
        self.cmds.append(np.asarray(u, float).copy())
        self.q, self.k = np.asarray(u, float).copy(), self.k + 1


class FakeLoop:
    """mode track until stop (latched) -> stand; off once pelvis_z < 0.45; target = ref value or 0 (stand)."""
    def __init__(self):
        self.stopped = False

    def tick(self, state, z, ref, stop):
        from humanoid_rl.runtime.stage2_policy import LoopOut
        if z < 0.45:
            return LoopOut(state.q.copy(), "off", "fallen")
        self.stopped = self.stopped or stop
        if self.stopped or ref is None:
            return LoopOut(np.zeros(2), "stand", "stopped")
        return LoopOut(np.full(2, ref), "track", "ok")


def gate(caps=CAP):
    from humanoid_safety.rl_gate import RLGate
    return RLGate(LIM, caps, 50.0, 0.3)


def test_complete_segment_no_violations():
    from humanoid_rl.live.mock_session import run_segment
    sim = FakeSim()
    o = run_segment(sim, FakeLoop(), gate(), NAMES, [0.5] * 20, LIM, CAP)
    assert o.steps == 20 and not o.fell and o.completion == 1.0 and o.violations == 0
    assert np.allclose(sim.cmds[0], 0.1) and np.allclose(sim.cmds[4], 0.5)       # rate-limited by the gate
    assert o.gate_counts["rate_limited"] == 4 and len(o.lat_ms) == 20


def test_fall_ends_segment():
    from humanoid_rl.live.mock_session import run_segment
    o = run_segment(FakeSim(fall_at=5), FakeLoop(), gate(), NAMES, [0.1] * 20, LIM, CAP)
    assert o.fell and o.steps == 5 and o.completion == pytest.approx(5 / 20)


def test_ungated_violations_counted():
    from humanoid_rl.live.mock_session import run_segment
    inf = {"a": np.inf, "b": np.inf}
    o = run_segment(FakeSim(), FakeLoop(), gate(inf), NAMES, [0.5] * 5, LIM, inf)
    assert o.violations == 0
    o = run_segment(FakeSim(), FakeLoop(), gate(inf), NAMES, [0.5] * 5, LIM, CAP)        # judged against real caps
    assert o.violations == 1


def test_stop_no_track_after_and_settle():
    from humanoid_rl.live.mock_session import run_segment
    sim = FakeSim()
    o = run_segment(sim, FakeLoop(), gate(), NAMES, [0.5] * 40, LIM, CAP, stop_at=10, default=np.zeros(2))
    assert o.track_after_stop == 0
    assert o.settle_s is not None and 0.0 < o.settle_s <= 0.2 + 1e-9                    # 0.5 rad at 0.1 / tick
    assert np.allclose(sim.cmds[-1], 0.0)


class MovingSim(FakeSim):
    """Joints move at most 0.01 rad / tick toward the command, so qd is reported (0.5 rad/s while moving)."""
    def state(self):
        s = super().state()
        s.qd = getattr(self, "qd", np.zeros(2)).copy()
        return s

    def step(self, u):
        self.cmds.append(np.asarray(u, float).copy())
        d = np.clip(np.asarray(u, float) - self.q, -0.01, 0.01)
        self.q, self.qd, self.k = self.q + d, d / 0.02, self.k + 1


def test_settle_needs_still_and_uses_the_given_reference():
    from humanoid_rl.live.mock_session import run_segment
    # reference 0.48: the joints reach |q - 0.48| <= 0.05 while still moving toward 0.5 (target held at 0.5 by stand)
    class HoldLoop(FakeLoop):
        def tick(self, state, z, ref, stop):
            from humanoid_rl.runtime.stage2_policy import LoopOut
            self.stopped = self.stopped or stop
            return LoopOut(np.full(2, 0.5), "stand" if self.stopped else "track", "ok")
    o = run_segment(MovingSim(), HoldLoop(), gate(), NAMES, [0.5] * 10, LIM, CAP, n_steps=100, stop_at=0,
                    default=np.full(2, 0.48), still_qd=0.05)
    # tick k reports q = 0.01 (k - 1): q = 0.5 at tick 51, but that state still carries the last step's speed (0.5
    # rad/s); the first still state is tick 52
    assert o.settle_s == pytest.approx(52 * 0.02)
    o2 = run_segment(MovingSim(), HoldLoop(), gate(), NAMES, [0.5] * 10, LIM, CAP, n_steps=100, stop_at=0,
                     default=np.full(2, 0.48))
    assert o2.settle_s == pytest.approx(44 * 0.02)         # position only: within 0.05 of 0.48 at q = 0.43 (tick 44)
    assert len(o.qs) == 100 and np.allclose(o.qs[-1], 0.5)


def test_check_verdict():
    from humanoid_rl.live.mock_session import SegOut, check
    th = {"completion_drop_max": 0.15, "stand_20s_falls_max": 0, "stand_20s_drift_max_m": 0.5, "safety_violations_max": 0,
          "track_after_stop_max": 0, "stop_falls_max": 0, "stop_settle_s_max": 1.0, "policy_latency_p99_ms_max": 20.0}
    s = SegOut(steps=100, n_ref=100, fell=False, completion=1.0, violations=0, track_after_stop=0, settle_s=0.5,
               gate_counts={}, lat_ms=[1.0], xy=[])
    r = check(th, {"walk": 0.80, "kick": 0.70}, {"walk": 0.95, "kick": 0.70}, (0, 0.2), [s], [1.0] * 100,
              violations=0)
    assert r["completion_drop"]["pass"] and r["verdict"] == "MOCK PASS"              # 0.80 >= 0.95 - 0.15 (boundary)
    r = check(th, {"walk": 0.79}, {"walk": 0.95}, (0, 0.2), [s], [1.0], violations=0)
    assert not r["completion_drop"]["pass"] and r["verdict"] == "MOCK FAIL"
    s2 = SegOut(**{**s.__dict__, "settle_s": None})
    r = check(th, {"walk": 0.9}, {"walk": 0.9}, (0, 0.2), [s2], [1.0], violations=0)
    assert not r["stop_settle"]["pass"]
    r = check(th, {"walk": 0.9}, {"walk": 0.9}, (1, 0.2), [s], [25.0] * 100, violations=1)
    assert not r["stand_20s"]["pass"] and not r["policy_latency_p99"]["pass"] and not r["safety_violations"]["pass"]
