"""Held-out offline checks for the Gazebo/ros2_control description (no ROS, no Gazebo; xacro from pip).

Spec (docs/description.md):
  urdf/g1_plus.urdf.xacro, args:
    fixed_base   (default true)   world link + fixed joint world->pelvis
    lock_legs    (default = fixed_base) leg joints become fixed (they would flop on a welded pelvis)
    ros2_control (default true)   <ros2_control> for arms (14) + waist (3) + neck (2) = 19 joints
    sim          (gz | mock, default gz)  gz_ros2_control/GazeboSimSystem or mock_components/GenericSystem
    controllers_yaml (default "") path handed to the gz_ros2_control plugin
  collisions: primitives only (no meshes); inertials and joint limits unchanged from upstream g1_pl.urdf.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

xacro = pytest.importorskip("xacro")

PKG = Path(__file__).resolve().parents[1]
TOP = PKG / "urdf/g1_plus.urdf.xacro"
UPSTREAM = PKG / "urdf/upstream/g1_pl.urdf"
MESHES = PKG / "meshes"
ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
CONTROLLED = ([f"{s}_{j}_joint" for s in ("left", "right") for j in ARM]
              + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "neck_pitch_joint", "neck_yaw_joint"])


def expand(**args):
    doc = xacro.process_file(str(TOP), mappings={k: str(v).lower() if isinstance(v, bool) else str(v)
                                                 for k, v in args.items()})
    return ET.fromstring(doc.toxml())


@pytest.fixture(scope="module")
def upstream():
    return ET.parse(UPSTREAM).getroot()


@pytest.fixture(scope="module")
def default():
    return expand()


def movable(root):
    return [j for j in root.findall("joint") if j.get("type") in ("revolute", "continuous", "prismatic")]


def limits(root):
    return {j.get("name"): (float(j.find("limit").get("lower")), float(j.find("limit").get("upper")),
                            float(j.find("limit").get("effort")), float(j.find("limit").get("velocity")))
            for j in movable(root)}


def total_mass(root):
    return sum(float(m.get("value")) for m in root.iter("mass"))


# ---------------------------------------------------------------- expansion / args
@pytest.mark.parametrize("args", [{}, dict(fixed_base=False), dict(fixed_base=True, lock_legs=False),
                                  dict(ros2_control=False), dict(sim="mock"), dict(controllers_yaml="/tmp/c.yaml")])
def test_expands(args):
    root = expand(**args)
    assert root.tag == "robot"


def test_fixed_base_default_on(default):
    j = [j for j in default.findall("joint") if j.find("parent").get("link") == "world"]
    assert len(j) == 1 and j[0].get("type") == "fixed" and j[0].find("child").get("link") == "pelvis"
    floating = expand(fixed_base=False)
    assert not [l for l in floating.findall("link") if l.get("name") == "world"]


def test_joint_lists(default, upstream):
    assert len(movable(upstream)) == 31
    assert sorted(j.get("name") for j in movable(default)) == sorted(CONTROLLED)   # legs locked by default
    free = expand(fixed_base=False)
    assert len(movable(free)) == 31
    assert len(movable(expand(fixed_base=True, lock_legs=False))) == 31


def test_limits_unchanged(default, upstream):
    up = limits(upstream)
    for name, lim in limits(expand(fixed_base=False)).items():
        assert lim == pytest.approx(up[name]), name


# ---------------------------------------------------------------- ros2_control
def test_ros2_control_block(default, upstream):
    rc = default.findall("ros2_control")
    assert len(rc) == 1
    plugin = rc[0].find("hardware/plugin").text.strip()
    assert plugin == "gz_ros2_control/GazeboSimSystem"
    names = [j.get("name") for j in rc[0].findall("joint")]
    assert names == CONTROLLED
    up = limits(upstream)
    for j in rc[0].findall("joint"):
        ci = j.findall("command_interface")
        assert [c.get("name") for c in ci] == ["position"]
        params = {p.get("name"): float(p.text) for p in ci[0].findall("param")}
        assert params["min"] == pytest.approx(up[j.get("name")][0])
        assert params["max"] == pytest.approx(up[j.get("name")][1])
        assert {s.get("name") for s in j.findall("state_interface")} == {"position", "velocity"}
    gz = [p for p in default.iter("plugin") if p.get("name") == "gz_ros2_control::GazeboSimROS2ControlPlugin"]
    assert len(gz) == 1


def test_mock_and_disabled(upstream):
    mock = expand(sim="mock")
    assert mock.find("ros2_control/hardware/plugin").text.strip() == "mock_components/GenericSystem"
    assert not [p for p in mock.iter("plugin") if p.get("name") == "gz_ros2_control::GazeboSimROS2ControlPlugin"]
    assert expand(ros2_control=False).findall("ros2_control") == []


# ---------------------------------------------------------------- physics sanity
def test_mass_unchanged(default, upstream):
    assert total_mass(expand(fixed_base=False)) == pytest.approx(total_mass(upstream), abs=1e-6)
    assert total_mass(default) == pytest.approx(total_mass(upstream), abs=1e-6)  # fixed joints keep links


def test_inertias_physical(default):
    for link in default.findall("link"):
        i = link.find("inertial/inertia")
        if i is None:
            continue
        I = np.array([[float(i.get("ixx")), float(i.get("ixy")), float(i.get("ixz"))],
                      [float(i.get("ixy")), float(i.get("iyy")), float(i.get("iyz"))],
                      [float(i.get("ixz")), float(i.get("iyz")), float(i.get("izz"))]])
        ev = np.linalg.eigvalsh(I)
        assert ev.min() > 0, link.get("name")
        assert ev[0] + ev[1] >= ev[2] * (1 - 1e-6), link.get("name")  # triangle inequality (Gazebo rejects otherwise)


def test_collisions_are_primitives(default, upstream):
    had = {l.get("name") for l in upstream.findall("link") if l.findall("collision")}
    for link in default.findall("link"):
        for c in link.findall("collision"):
            assert c.find("geometry/mesh") is None, link.get("name")
        if link.get("name") in had:
            assert link.findall("collision"), f"{link.get('name')} lost its collision"


def test_mesh_paths_resolve(default):
    files = [m.get("filename") for m in default.iter("mesh")]
    assert files and all(f.startswith("package://humanoid_description/meshes/") for f in files)
    if not any(MESHES.glob("*.STL")):
        pytest.skip("meshes not fetched (scripts/fetch_meshes.sh)")
    missing = [f for f in files if not (MESHES / f.rsplit("/", 1)[1]).exists()]
    assert not missing, missing
