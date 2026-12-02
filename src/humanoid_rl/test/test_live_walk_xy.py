"""Operator walking xy for the live policy (user decision 2026-12-02; tests committed BEFORE the code).
Teleop's /humanoid/base/pose_request carries x = y = 0 (the kinematic path takes the base xy from the safety node's
foot lock), so the policy got no forward / side velocity. Behind flag rl_live_walk_xy (default off) the policy node
takes the xy from /humanoid/base/raw (teleop's foot lock on the operator's RAW legs); yaw and height stay from
pose_request. Also: the reference velocity uses the real time between the two base messages (camera rate, ~30 Hz),
not the policy period (the old 1/50 s overstated speeds by ~50/30).
Spec humanoid_rl.runtime.live_reference:
  walk_xy(prev_xy, raw_xy, raw_age_s, stale_s) -> np (2,): raw_xy when it is fresh (age <= stale_s), else prev_xy
    (the base holds -> zero velocity); prev_xy None -> zeros
  base_dt(t0, t1, nominal) -> t1 - t0 when 0 < t1 - t0 <= 5 * nominal, else nominal
Wiring (static): stage2_policy_node subscribes to /humanoid/base/raw only when enabled("rl_live_walk_xy"), uses walk_xy
  and base_dt, and no longer divides by the policy rate in body_velocity."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
NODE = ROOT / "src/humanoid_rl/humanoid_rl/live/stage2_policy_node.py"


def test_flag_default_off():
    assert yaml.safe_load((ROOT / "config/features.yaml").read_text())["rl_live_walk_xy"] is False


def test_walk_xy_fresh_or_hold():
    from humanoid_rl.runtime.live_reference import walk_xy
    assert np.allclose(walk_xy(None, np.array([0.3, -0.1]), 0.01, 0.3), [0.3, -0.1])
    assert np.allclose(walk_xy(np.array([0.2, 0.0]), np.array([0.5, 0.5]), 0.5, 0.3), [0.2, 0.0])     # stale: hold
    assert np.allclose(walk_xy(None, None, 0.0, 0.3), [0.0, 0.0])
    assert np.allclose(walk_xy(np.array([0.2, 0.0]), None, 0.0, 0.3), [0.2, 0.0])


def test_base_dt():
    from humanoid_rl.runtime.live_reference import base_dt
    assert base_dt(1.0, 1.0333, 0.02) == pytest.approx(0.0333)
    assert base_dt(1.0, 1.0, 0.02) == 0.02                      # same stamp
    assert base_dt(1.0, 0.9, 0.02) == 0.02                      # out of order
    assert base_dt(1.0, 2.0, 0.02) == 0.02                      # gap (> 5 periods): no huge velocity spike


def test_walking_reference_velocity():
    from humanoid_rl.runtime.live_reference import base_dt, body_velocity, walk_xy
    xy0 = walk_xy(None, np.array([0.0, 0.0]), 0.0, 0.3)
    xy1 = walk_xy(xy0, np.array([0.01, 0.0]), 0.0, 0.3)         # 1 cm forward in one camera frame (30 fps)
    v, h, wz = body_velocity(xy0, xy1, 0.0, 0.0, 0.78, 0.78, 0.78, base_dt(0.0, 1 / 30, 0.02))
    assert v[0] == pytest.approx(0.3) and abs(v[1]) < 1e-12 and h == 0.0 and wz == 0.0


def _fn(name):
    for n in ast.walk(ast.parse(NODE.read_text())):
        if isinstance(n, ast.FunctionDef) and n.name == name:
            return ast.unparse(n)
    raise AssertionError(name)


def test_policy_node_wiring():
    src = NODE.read_text()
    assert 'enabled("rl_live_walk_xy")' in src and '"/humanoid/base/raw"' in src
    i = src.index('"/humanoid/base/raw"')
    assert 'enabled("rl_live_walk_xy")' in src[max(0, i - 300):i]
    assert "walk_xy(" in src and "base_dt(" in src
    assert "1.0 / self.rate" not in _fn("_reference")
