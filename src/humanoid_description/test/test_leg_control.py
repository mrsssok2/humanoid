"""Held-out tests (committed before the code): leg joints in ros2_control for the KINEMATIC leg animation.

Spec: g1_plus.urdf.xacro arg leg_control (default false). With fixed_base:=false lock_legs:=false leg_control:=true
the single <ros2_control> block lists the 19 upper-body joints and then the 12 LEG_JOINTS (position command with the
URDF min/max, position + velocity state). Default: unchanged (19). controllers.yaml (generated) has
leg_trajectory_controller (JointTrajectoryController) on exactly LEG_JOINTS, registered in controller_manager.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

from humanoid_common.joints import LEG_JOINTS

xacro = pytest.importorskip("xacro")
PKG = Path(__file__).resolve().parents[1]
ROOT = PKG.parents[1]


def expand(**a):
    return ET.fromstring(xacro.process_file(str(PKG / "urdf/g1_plus.urdf.xacro"),
                                            mappings={k: str(v).lower() for k, v in a.items()}).toxml())


def rc_joints(root):
    return [j.get("name") for j in root.find("ros2_control").findall("joint")]


def test_default_has_no_legs():
    assert len(rc_joints(expand())) == 19
    assert len(rc_joints(expand(fixed_base=False, lock_legs=True))) == 19


def test_leg_control_adds_the_12_legs():
    root = expand(fixed_base=False, lock_legs=False, leg_control=True)
    names = rc_joints(root)
    assert len(names) == 31 and tuple(names[19:]) == LEG_JOINTS
    up = ET.parse(PKG / "urdf/upstream/g1_pl.urdf").getroot()
    lim = {j.get("name"): j.find("limit") for j in up.findall("joint") if j.find("limit") is not None}
    for j in root.find("ros2_control").findall("joint"):
        if j.get("name") in LEG_JOINTS:
            p = {x.get("name"): float(x.text) for x in j.find("command_interface").findall("param")}
            assert p["min"] == pytest.approx(float(lim[j.get("name")].get("lower")))
            assert p["max"] == pytest.approx(float(lim[j.get("name")].get("upper")))


def test_leg_controller_yaml():
    cfg = yaml.safe_load((ROOT / "src/humanoid_control/config/controllers.yaml").read_text())
    assert "leg_trajectory_controller" in cfg["controller_manager"]["ros__parameters"]
    assert tuple(cfg["leg_trajectory_controller"]["ros__parameters"]["joints"]) == LEG_JOINTS
