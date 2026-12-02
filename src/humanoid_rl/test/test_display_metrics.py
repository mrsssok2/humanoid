"""Version A display check metrics (tests committed 2026-12-02 BEFORE the code; thresholds display_check in
live_mock_thresholds.yaml, 9f4e9cf). Pure functions used by scripts/rl_display_probe.py.

Spec humanoid_rl.live.display_metrics:
  latest_before(samples, t) -> value of the last (t_i, v) with t_i <= t, else None (samples sorted by time)
  joint_errors(gz, mj, names) -> [max_n |gz_v[n] - mj_v[n]|] per Gazebo sample with a MuJoCo sample at or before it
  base_errors(gz, mj) -> [|gz_xyz - mj_xyz|] (same pairing)
  neck_violations(cmds, limits, caps, rate_hz) -> commands outside limits or a step above cap / rate_hz (+1e-9) from
      the previous command (cmds: [(t, {joint: q})])
  rtf(clock) -> (sim_last - sim_first) / (wall_last - wall_first) from [(wall, sim)]
  judge(th, m) -> {check: {"pass", "value"}} + verdict "DISPLAY PASS" | "DISPLAY FAIL"; m: caption_ok, joint_err, base_err,
      neck_violations, rtf; p95 via numpy percentile; an empty error list fails
"""
import numpy as np
import pytest


def test_latest_before_and_pairing():
    from humanoid_rl.live.display_metrics import base_errors, joint_errors, latest_before
    mj = [(1.0, {"a": 0.0, "b": 0.0}), (2.0, {"a": 1.0, "b": 0.5})]
    assert latest_before(mj, 0.5) is None and latest_before(mj, 1.5)["a"] == 0.0 and latest_before(mj, 2.0)["a"] == 1.0
    gz = [(0.5, {"a": 9.0, "b": 9.0}), (1.5, {"a": 0.1, "b": -0.2}), (2.5, {"a": 1.0, "b": 0.45})]
    assert joint_errors(gz, mj, ["a", "b"]) == pytest.approx([0.2, 0.05])
    assert base_errors([(1.5, (0.0, 0.0, 0.8))], [(1.0, (0.03, 0.04, 0.8))]) == pytest.approx([0.05])


def test_neck_violations():
    from humanoid_rl.live.display_metrics import neck_violations
    lim, caps = {"n": (-0.5, 0.5)}, {"n": 2.5}                     # 0.05 / command at 50 Hz
    cmds = [(0.0, {"n": 0.0}), (0.02, {"n": 0.05}), (0.04, {"n": 0.11}), (0.06, {"n": 0.6})]
    assert neck_violations(cmds, lim, caps, 50.0) == 2


def test_rtf_and_judge():
    from humanoid_rl.live.display_metrics import judge, rtf
    assert rtf([(0.0, 10.0), (10.0, 19.0)]) == pytest.approx(0.9)
    th = {"caption_published": True, "display_joint_err_p95_rad_max": 0.05, "display_base_err_p95_m_max": 0.03,
          "neck_violations_max": 0, "real_time_factor_min": 0.9}
    ok = dict(caption_ok=True, joint_err=[0.01] * 100, base_err=[0.01] * 100, neck_violations=0, rtf=0.9)
    r = judge(th, ok)
    assert r["verdict"] == "DISPLAY PASS"
    for k, v in (("caption_ok", False), ("joint_err", [0.06] * 100), ("base_err", []), ("neck_violations", 1),
                 ("rtf", 0.89)):
        assert judge(th, {**ok, k: v})["verdict"] == "DISPLAY FAIL", k
