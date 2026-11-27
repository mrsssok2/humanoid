"""controllers.yaml must drive exactly the joints that the ros2_control block exposes."""
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]


def test_controller_joints_match_ros2_control():
    xacro = pytest.importorskip("xacro")
    root = ET.fromstring(xacro.process_file(str(ROOT / "src/humanoid_description/urdf/g1_plus.urdf.xacro")).toxml())
    rc = [j.get("name") for j in root.find("ros2_control").findall("joint")]
    cfg = yaml.safe_load((ROOT / "src/humanoid_control/config/controllers.yaml").read_text())
    for ctl in ("upper_body_position_controller", "upper_body_trajectory_controller"):
        assert cfg[ctl]["ros__parameters"]["joints"] == rc
        assert ctl in cfg["controller_manager"]["ros__parameters"]
