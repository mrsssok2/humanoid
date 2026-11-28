"""Held-out tests (committed before the code): the safety gate for the (kinematic) base velocity.

Spec:
  safety.yaml gets  walk: {max_speed: {vx_m_s, vy_m_s, wz_rad_s}, request_timeout_s}  (all > 0, finite; missing or
  bad -> ValueError, like every other clamp). SafetyConfig.walk_max_speed = (vx, vy, wz), .walk_request_timeout_s.
  humanoid_safety.base_gate.BaseVelocityGate(cfg).step(u, u_t, now, allowed) -> BaseCmd(v=(vx, vy, wz), status)
    u: walk intent as a fraction of the max speed per axis (humanoid_teleop.walk), u_t its stamp.
    status "ok"       v = u * max
           "clamped"  any |u| > 1: that axis is limited to +-max
           "blocked"  allowed False (stopped, mode != camera, flag off) -> v = 0
           "stale"    no request, or now - u_t > request_timeout_s -> v = 0
           "invalid"  non-finite / wrong length -> v = 0
    |v| never exceeds the max speed on any axis.
  safety_node: subscribes /humanoid/walk/intent, publishes /humanoid/base/cmd_vel (the ONLY publisher), zero on stop
  immediately (in _apply_stop), walking allowed only in mode "camera" and with the camera_walk_kinematic flag.
  No numeric clamp constants in base_gate.py.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import yaml

from humanoid_safety.base_gate import BaseVelocityGate
from humanoid_safety.config import load_safety_config

PKG = Path(__file__).resolve().parents[1]
CFG = PKG / "config/safety.yaml"


@pytest.fixture(scope="module")
def cfg():
    return load_safety_config()


@pytest.fixture(scope="module")
def vmax():
    w = yaml.safe_load(CFG.read_text())["walk"]
    return (w["max_speed"]["vx_m_s"], w["max_speed"]["vy_m_s"], w["max_speed"]["wz_rad_s"]), w["request_timeout_s"]


def test_config_loaded(cfg, vmax):
    assert cfg.walk_max_speed == pytest.approx(vmax[0])
    assert cfg.walk_request_timeout_s == pytest.approx(vmax[1])
    assert all(0 < v < 1.0 for v in cfg.walk_max_speed)       # kinematic MVP: slow (m/s, rad/s)


@pytest.mark.parametrize("change", [{"vx_m_s": 0}, {"vy_m_s": -0.1}, {"wz_rad_s": float("inf")}, {"vx_m_s": "fast"}])
def test_bad_walk_config_rejected(tmp_path, change):
    d = yaml.safe_load(CFG.read_text())
    d["walk"]["max_speed"].update(change)
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(ValueError):
        load_safety_config(p)


def test_missing_walk_section_rejected(tmp_path):
    d = yaml.safe_load(CFG.read_text())
    del d["walk"]
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(ValueError):
        load_safety_config(p)


def test_ok_scales_by_max(cfg):
    g = BaseVelocityGate(cfg)
    out = g.step((0.5, -0.25, 1.0), 10.0, 10.01, True)
    assert out.status == "ok"
    assert out.v == pytest.approx((0.5 * cfg.walk_max_speed[0], -0.25 * cfg.walk_max_speed[1], cfg.walk_max_speed[2]))


def test_clamped(cfg):
    g = BaseVelocityGate(cfg)
    out = g.step((3.0, -7.0, 0.0), 10.0, 10.01, True)
    assert out.status == "clamped"
    assert out.v == pytest.approx((cfg.walk_max_speed[0], -cfg.walk_max_speed[1], 0.0))


@pytest.mark.parametrize("u", [(1e9, 1e9, -1e9), (1.0, 1.0, 1.0), (-1, -1, -1)])
def test_never_exceeds_max(cfg, u):
    out = BaseVelocityGate(cfg).step(u, 0.0, 0.0, True)
    assert all(abs(v) <= m + 1e-12 for v, m in zip(out.v, cfg.walk_max_speed))


def test_blocked_is_zero(cfg):
    out = BaseVelocityGate(cfg).step((1.0, 1.0, 1.0), 10.0, 10.0, False)
    assert out.status == "blocked" and out.v == (0.0, 0.0, 0.0)


def test_stale_and_missing_are_zero(cfg):
    g = BaseVelocityGate(cfg)
    out = g.step((1.0, 0.0, 0.0), 10.0, 10.0 + cfg.walk_request_timeout_s * 1.5, True)
    assert out.status == "stale" and out.v == (0.0, 0.0, 0.0)
    out = g.step(None, None, 10.0, True)
    assert out.status == "stale" and out.v == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("u", [(math.nan, 0, 0), (0, math.inf, 0), (1.0, 0.0), "abc"])
def test_invalid_is_zero(cfg, u):
    out = BaseVelocityGate(cfg).step(u, 10.0, 10.0, True)
    assert out.status == "invalid" and out.v == (0.0, 0.0, 0.0)


def test_no_numeric_constants_in_gate():
    tree = ast.parse((PKG / "humanoid_safety/base_gate.py").read_text())
    nums = [c.value for c in ast.walk(tree) if isinstance(c, ast.Constant) and isinstance(c.value, (int, float))
            and not isinstance(c.value, bool) and c.value not in (0, 0.0, 1, 1.0, -1, 3)]
    assert not nums, nums


def test_safety_node_owns_base_cmd_and_stop_zeroes_it():
    src = (PKG / "humanoid_safety/safety_node.py").read_text()
    assert "/humanoid/walk/intent" in src and "/humanoid/base/cmd_vel" in src and "BaseVelocityGate" in src
    assert "camera_walk_kinematic" in src
    tree = ast.parse(src)
    stop = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_apply_stop")
    assert "_publish_base_zero" in ast.unparse(stop)
    root = PKG.parents[1]
    pubs = [p for p in root.glob("src/*/*/*.py") if '"/humanoid/base/cmd_vel"' in p.read_text()
            and "create_publisher(" in p.read_text() and "TwistStamped, \"/humanoid/base/cmd_vel\"" in p.read_text()]
    assert [p.name for p in pubs] == ["safety_node.py"], pubs
