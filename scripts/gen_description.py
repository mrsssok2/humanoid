#!/usr/bin/env python3
"""Generate the G1+ description xacro pieces from the unmodified upstream URDF (offline, numpy only).

Inputs : src/humanoid_description/urdf/upstream/g1_pl.urdf, src/humanoid_description/meshes/*.STL
Outputs (committed, deterministic):
  urdf/g1_plus_core.urdf.xacro        links/joints; package:// meshes; mesh collisions -> fitted primitives;
                                      leg joints typed ${leg_joint_type}; property pelvis_height
  urdf/g1_plus.ros2_control.xacro     macro: arms + waist + neck (+ the 12 leg joints if legs:=true, for the
                                      KINEMATIC leg animation), position command with URDF min/max
  ../humanoid_control/config/controllers.yaml
  ../../docs/collision_fit.md         per-link primitive vs mesh fit report

Primitive fit: oriented bounding box from PCA of the mesh vertices. If the longest extent is > 1.8x the
next one -> cylinder along that axis (radius = max radial distance of the vertices from the axis, so it
covers the mesh); else -> box (covers by construction). Inertials, visuals, joints and limits are copied
verbatim.
"""
import math
import re
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src/humanoid_description"
UPSTREAM = PKG / "urdf/upstream/g1_pl.urdf"
MESHES = PKG / "meshes"
LEG = re.compile(r"_(hip|knee|ankle)_")
ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
CONTROLLED = ([f"{s}_{j}_joint" for s in ("left", "right") for j in ARM]
              + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "neck_pitch_joint", "neck_yaw_joint"])
LEGS = [f"{s}_{j}_joint" for s in ("left", "right") for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
sys.path[:0] = [str(ROOT / "src/humanoid_common"), str(ROOT / "src/humanoid_teleop")]
from humanoid_teleop.retarget.kinematics import URDFModel, rpy_to_matrix  # noqa: E402


def read_stl(path: Path) -> np.ndarray:
    b = path.read_bytes()
    if len(b) >= 84:
        n = struct.unpack_from("<I", b, 80)[0]
        if 84 + 50 * n == len(b):
            rec = np.frombuffer(b, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
            return np.unique(rec["v"].reshape(-1, 3).astype(float), axis=0)
    txt = b.decode("ascii", "ignore")
    v = re.findall(r"vertex\s+(\S+)\s+(\S+)\s+(\S+)", txt)
    return np.unique(np.array(v, float), axis=0)


def matrix_to_rpy(R):
    p = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(math.cos(p)) > 1e-9:
        r, y = math.atan2(R[2, 1], R[2, 2]), math.atan2(R[1, 0], R[0, 0])
    else:
        r, y = math.atan2(-R[1, 2], R[1, 1]), 0.0
    return r, p, y


def fit_primitive(V):
    """Return (kind, origin_xyz, origin_rpy, dims, stats) for vertices V (link frame)."""
    c = V.mean(axis=0)
    w, E = np.linalg.eigh(np.cov((V - c).T))
    E = E[:, ::-1]                                   # principal axes, largest variance first
    if np.linalg.det(E) < 0:
        E[:, 2] *= -1
    L = (V - c) @ E
    lo, hi = L.min(axis=0), L.max(axis=0)
    ext = hi - lo
    center = c + E @ ((lo + hi) / 2)
    mesh_aabb_vol = float(np.prod(V.max(axis=0) - V.min(axis=0)))
    if ext[0] > 1.8 * ext[1]:
        Lc = L - (lo + hi) / 2
        radius = float(np.sqrt(Lc[:, 1] ** 2 + Lc[:, 2] ** 2).max())
        # URDF cylinders run along z: build a frame whose z is the principal axis
        R = np.column_stack([E[:, 1], E[:, 2], E[:, 0]])
        kind, dims, vol = "cylinder", (radius, float(ext[0])), math.pi * radius ** 2 * ext[0]
    else:
        R = E
        kind, dims, vol = "box", tuple(float(x) for x in ext), float(np.prod(ext))
    return kind, center, matrix_to_rpy(R), dims, dict(obb_vol=float(np.prod(ext)), prim_vol=vol, aabb_vol=mesh_aabb_vol)


def fmt(v):
    return " ".join(f"{x:.6g}" for x in v)


def main():
    tree = ET.parse(UPSTREAM)
    robot = tree.getroot()
    report = ["| link | primitive | dims (m) | primitive / OBB volume |", "|---|---|---|---|"]
    if not any(MESHES.glob("*.STL")):
        sys.exit("meshes missing: run scripts/fetch_meshes.sh first")
    for link in robot.findall("link"):
        for m in link.iter("mesh"):
            m.set("filename", "package://humanoid_description/meshes/" + Path(m.get("filename")).name)
        for col in link.findall("collision"):
            mesh = col.find("geometry/mesh")
            if mesh is None:
                continue
            V = read_stl(MESHES / Path(mesh.get("filename")).name)
            V = V * np.array([float(x) for x in (mesh.get("scale") or "1 1 1").split()])  # e.g. mm meshes
            o = col.find("origin")
            if o is not None:
                Ro = rpy_to_matrix(*[float(x) for x in (o.get("rpy") or "0 0 0").split()])
                V = V @ Ro.T + np.array([float(x) for x in (o.get("xyz") or "0 0 0").split()])
                col.remove(o)
            kind, xyz, rpy, dims, st = fit_primitive(V)
            geom = col.find("geometry")
            geom.remove(mesh)
            if kind == "box":
                ET.SubElement(geom, "box", size=fmt(dims))
            else:
                ET.SubElement(geom, "cylinder", radius=f"{dims[0]:.6g}", length=f"{dims[1]:.6g}")
            origin = ET.Element("origin", xyz=fmt(xyz), rpy=fmt(rpy))
            col.insert(0, origin)
            report.append(f"| {link.get('name')} | {kind} | {fmt(dims)} | {st['prim_vol'] / st['obb_vol']:.2f} |")
    for j in robot.findall("joint"):
        if LEG.search(j.get("name")) and j.get("type") == "revolute":
            j.set("type", "${leg_joint_type}")

    # pelvis height for the fixed base: lowest foot collision point at q = 0 sits at z = 0.005
    model = URDFModel(UPSTREAM)
    lowest = 0.0
    for side in ("left", "right"):
        ch = model.chain("pelvis", f"{side}_ankle_roll_link")
        T = ch.fk(np.zeros(len(ch))).tip
        foot = robot.find(f"link[@name='{side}_ankle_roll_link']")
        for col in foot.findall("collision"):
            s = col.find("geometry/sphere")
            o = col.find("origin")
            p = np.array([float(x) for x in o.get("xyz").split()]) if o is not None else np.zeros(3)
            r = float(s.get("radius")) if s is not None else 0.0
            lowest = min(lowest, (T[:3, :3] @ p + T[:3, 3])[2] - r)
    pelvis_height = -lowest + 0.005

    body = "\n".join("  " + ET.tostring(e, encoding="unicode").strip() for e in robot)
    core = f"""<?xml version="1.0"?>
<!-- GENERATED by scripts/gen_description.py from urdf/upstream/g1_pl.urdf (Unitree, BSD-3-Clause). Do not edit. -->
<robot xmlns:xacro="http://www.ros.org/wiki/xacro">
  <xacro:property name="pelvis_height" value="{pelvis_height:.4f}"/>
{body}
</robot>
"""
    (PKG / "urdf/g1_plus_core.urdf.xacro").write_text(core)

    lim = model.limits()

    def rc_joint(n):
        lo, hi = lim[n]
        return f"""      <joint name="{n}">
        <command_interface name="position">
          <param name="min">{lo:.10g}</param>
          <param name="max">{hi:.10g}</param>
        </command_interface>
        <state_interface name="position">
          <param name="initial_value">0.0</param>
        </state_interface>
        <state_interface name="velocity"/>
      </joint>"""

    joints = [rc_joint(n) for n in CONTROLLED]
    legs = [rc_joint(n) for n in LEGS]
    rc = f"""<?xml version="1.0"?>
<!-- GENERATED by scripts/gen_description.py. Limits copied from upstream g1_pl.urdf. Do not edit. -->
<robot xmlns:xacro="http://www.ros.org/wiki/xacro">
  <xacro:macro name="g1_plus_ros2_control" params="sim legs:=false">
    <ros2_control name="g1_plus_upper_body" type="system">
      <hardware>
        <xacro:if value="${{sim == 'gz'}}"><plugin>gz_ros2_control/GazeboSimSystem</plugin></xacro:if>
        <xacro:if value="${{sim == 'mock'}}"><plugin>mock_components/GenericSystem</plugin></xacro:if>
      </hardware>
{chr(10).join(joints)}
      <xacro:if value="${{legs}}">
{chr(10).join(legs)}
      </xacro:if>
    </ros2_control>
  </xacro:macro>
</robot>
"""
    (PKG / "urdf/g1_plus.ros2_control.xacro").write_text(rc)

    jl = "\n".join(f"      - {n}" for n in CONTROLLED)
    ll = "\n".join(f"      - {n}" for n in LEGS)
    ctl = f"""# GENERATED by scripts/gen_description.py. 19 upper-body joints (arms, waist, neck); 12 legs (leg_control only).
controller_manager:
  ros__parameters:
    update_rate: 500
    joint_state_broadcaster:
      type: joint_state_broadcaster/JointStateBroadcaster
    upper_body_position_controller:
      type: position_controllers/JointGroupPositionController
    upper_body_trajectory_controller:
      type: joint_trajectory_controller/JointTrajectoryController
    leg_trajectory_controller:                  # only with leg_control:=true (KINEMATIC leg animation)
      type: joint_trajectory_controller/JointTrajectoryController

upper_body_position_controller:
  ros__parameters:
    joints:
{jl}

upper_body_trajectory_controller:
  ros__parameters:
    joints:
{jl}
    command_interfaces: [position]
    state_interfaces: [position, velocity]
    allow_partial_joints_goal: true
    # camera mode streams single-point trajectories (one per safety-node tick): each new one replaces the last
    allow_nonzero_velocity_at_trajectory_end: true
    interpolation_method: splines
    state_publish_rate: 50.0
    action_monitor_rate: 20.0
    constraints:
      stopped_velocity_tolerance: 0.0     # tracking is judged by the safety node + day-1 probe, not by JTC
      goal_time: 0.0

leg_trajectory_controller:
  ros__parameters:
    joints:
{ll}
    command_interfaces: [position]
    state_interfaces: [position, velocity]
    allow_partial_joints_goal: true
    allow_nonzero_velocity_at_trajectory_end: true
    interpolation_method: splines
    state_publish_rate: 50.0
    action_monitor_rate: 20.0
    constraints:
      stopped_velocity_tolerance: 0.0
      goal_time: 0.0
"""
    cdir = ROOT / "src/humanoid_control/config"
    cdir.mkdir(exist_ok=True)
    (cdir / "controllers.yaml").write_text(ctl)
    (ROOT / "docs/collision_fit.md").write_text(
        "# Collision primitives fitted to G1+ meshes (generated by scripts/gen_description.py)\n\n"
        "Primitives fully cover each mesh's vertices. The ratio shows how loose a cylinder is relative to the\n"
        "mesh's oriented bounding box (boxes are the OBB itself, ratio 1.00).\n"
        f"Fixed-base pelvis height (feet 5 mm above ground at q = 0): **{pelvis_height:.4f} m**.\n\n"
        + "\n".join(report) + "\n")
    print(f"wrote core xacro, ros2_control xacro, controllers.yaml; {len(report) - 2} collisions simplified; "
          f"pelvis_height {pelvis_height:.4f} m")


if __name__ == "__main__":
    main()
