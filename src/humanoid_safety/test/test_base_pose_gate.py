"""Held-out tests (committed before the code): safety gate for the full-body emulator's base POSE (KINEMATIC).

Spec: safety.yaml  full_body: {max_speed_xy_m_s, max_speed_z_m_s, max_ang_speed_rad_s, max_roll_rad, max_yaw_rad,
  z_range_m: [down, up] (relative to the stand height, down < 0 < up), stale_timeout_s}  (bad / missing -> ValueError).
humanoid_safety.base_pose_gate.BasePoseGate(cfg, stand_z, rate_hz).step(req (x, y, z, roll, yaw) | None, req_t, now,
  allowed) -> PoseCmd(pose (x, y, z, roll, yaw), status):
  first pose = (0, 0, stand_z, 0, 0); per tick moves toward req by at most max_speed_xy / rate (xy, as a vector),
  max_speed_z / rate, max_ang_speed / rate; roll clamped to +-max_roll, yaw to +-max_yaw, z to stand_z + z_range;
  blocked (allowed False) / stale / invalid -> hold the last pose; freeze() -> hold where it is (stop).
safety_node: subscribes /humanoid/base/pose_request (flag camera_full_body), ONLY publisher of /humanoid/base/pose_cmd,
  _apply_stop freezes it (_hold_base_pose).
"""
from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import yaml

from humanoid_safety.base_pose_gate import BasePoseGate
from humanoid_safety.config import load_safety_config

PKG = Path(__file__).resolve().parents[1]
CFGF = PKG / "config/safety.yaml"
Z0, RATE = 0.81, 50.0


@pytest.fixture(scope="module")
def cfg():
    return load_safety_config()


def run(g, req, n, t0=0.0, allowed=True):
    out = None
    for k in range(n):
        t = t0 + k / RATE
        out = g.step(req, t, t, allowed)
    return out


def test_config(cfg):
    d = yaml.safe_load(CFGF.read_text())["full_body"]
    fb = cfg.full_body
    for k, v in d.items():
        assert fb[k] == pytest.approx(v)
    assert fb["z_range_m"][0] < 0 < fb["z_range_m"][1]


@pytest.mark.parametrize("key,val", [("max_speed_xy_m_s", 0), ("max_roll_rad", -1), ("z_range_m", [0.1, 0.2]),
                                     ("stale_timeout_s", float("nan"))])
def test_bad_config(tmp_path, key, val):
    d = yaml.safe_load(CFGF.read_text())
    d["full_body"][key] = val
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(ValueError):
        load_safety_config(p)


def test_starts_at_stand_and_rate_limits(cfg):
    g = BasePoseGate(cfg, Z0, RATE)
    out = g.step((1.0, 1.0, Z0, 0.0, 0.0), 0.0, 0.0, True)
    assert math.hypot(out.pose[0], out.pose[1]) == pytest.approx(cfg.full_body["max_speed_xy_m_s"] / RATE)
    assert out.status == "rate_limited"
    out = run(g, (0.3, 0.0, Z0, 0.0, 0.0), 200)
    assert out.pose[:2] == pytest.approx((0.3, 0.0)) and out.status == "ok"


def test_clamps(cfg):
    fb = cfg.full_body
    g = BasePoseGate(cfg, Z0, RATE)
    out = run(g, (0.0, 0.0, Z0 + 5.0, 2.0, -3.0), 1000)
    assert out.pose[2] == pytest.approx(Z0 + fb["z_range_m"][1])
    assert out.pose[3] == pytest.approx(fb["max_roll_rad"]) and out.pose[4] == pytest.approx(-fb["max_yaw_rad"])
    out = run(g, (0.0, 0.0, Z0 - 5.0, 0.0, 0.0), 1000, 30.0)
    assert out.pose[2] == pytest.approx(Z0 + fb["z_range_m"][0])


def test_hold_cases(cfg):
    g = BasePoseGate(cfg, Z0, RATE)
    p = run(g, (0.1, 0.0, Z0, 0.0, 0.0), 100).pose
    assert g.step((1.0, 0, Z0, 0, 0), 5.0, 5.0, False).pose == p
    assert g.step((1.0, 0, Z0, 0, 0), 5.0, 5.0 + cfg.full_body["stale_timeout_s"] * 2, True).status == "stale"
    assert g.step((math.nan, 0, Z0, 0, 0), 6.0, 6.0, True).status == "invalid"
    assert g.step(None, None, 6.0, True).pose == p
    g.freeze()
    assert g.step((1.0, 0, Z0, 0, 0), 7.0, 7.0, False).pose == p


def test_no_numeric_constants():
    tree = ast.parse((PKG / "humanoid_safety/base_pose_gate.py").read_text())
    nums = [c.value for c in ast.walk(tree) if isinstance(c, ast.Constant) and isinstance(c.value, (int, float))
            and not isinstance(c.value, bool) and c.value not in (0, 0.0, 1, 1.0, -1, 5)]
    assert not nums, nums


def test_node_owns_pose_cmd():
    src = (PKG / "humanoid_safety/safety_node.py").read_text()
    assert "/humanoid/base/pose_request" in src and "BasePoseGate" in src
    stop = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "_apply_stop")
    assert "_hold_base_pose" in ast.unparse(stop)
    root = PKG.parents[1]
    pubs = [p.name for p in root.glob("src/humanoid_*/humanoid_*/**/*.py")
            if 'create_publisher(PoseStamped, "/humanoid/base/pose_cmd"' in p.read_text()]
    assert pubs == ["safety_node.py"], pubs


def test_foot_lock_on_measured_legs_in_safety_node():
    """Held-out (before the fix): v2 mock check, hip shake: robot feet drifted 3.4 cm (limit 3) because the base
    came from the TARGET legs while the robot's measured legs lag (40 ms mock, ~0.2 s Gazebo). Spec: the safety
    node runs the foot lock (humanoid_common.foot_lock.FootLock) on the MEASURED leg joints with the gated
    orientation; /humanoid/base/pose_request carries the orientation (yaw, roll) and position.z = flight above the
    feet-on-floor height (x, y ignored); the result goes through BasePoseGate. FootLock lives in humanoid_common
    (humanoid_teleop.retarget.foot_lock is an alias)."""
    src = (PKG / "humanoid_safety/safety_node.py").read_text()
    assert "FootLock" in src and "leg_measured" in src
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "_full_body_pose")
    body = ast.unparse(fn)
    assert "self.footlock.update(" in body and "self.leg_measured" in body
    import humanoid_common.foot_lock as a
    import humanoid_teleop.retarget.foot_lock as b
    assert a.FootLock is b.FootLock
