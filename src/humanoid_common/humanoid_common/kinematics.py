"""Minimal URDF kinematics in pure numpy (no ROS, no URDF library).

Only what retargeting needs: parse joints, extract a serial chain between two links,
forward kinematics that also returns each movable joint's world origin and axis
(so the IK can build an analytic geometric Jacobian).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from os import PathLike

import numpy as np


def rot_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation about a unit axis."""
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    C = 1.0 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


def rpy_to_matrix(r: float, p: float, y: float) -> np.ndarray:
    """URDF convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def _vec(s: str | None, default=(0.0, 0.0, 0.0)) -> np.ndarray:
    return np.array([float(v) for v in s.split()]) if s else np.array(default, float)


@dataclass
class Joint:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray            # 4x4 parent->joint frame at q = 0
    axis: np.ndarray              # unit axis in joint frame
    lower: float = -np.inf
    upper: float = np.inf

    @property
    def movable(self) -> bool:
        return self.type in ("revolute", "continuous")


class URDFModel:
    def __init__(self, path: str | PathLike):
        root = ET.parse(path).getroot()
        self.name = root.get("name")
        self.joints: dict[str, Joint] = {}
        self._by_child: dict[str, Joint] = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            T = np.eye(4)
            if o is not None:
                T[:3, :3] = rpy_to_matrix(*_vec(o.get("rpy")))
                T[:3, 3] = _vec(o.get("xyz"))
            a = j.find("axis")
            axis = _vec(a.get("xyz") if a is not None else None, (1.0, 0.0, 0.0))
            n = np.linalg.norm(axis)
            lim = j.find("limit")
            lo, hi = -np.inf, np.inf
            if lim is not None and j.get("type") == "revolute":
                lo, hi = float(lim.get("lower", "-inf")), float(lim.get("upper", "inf"))
            joint = Joint(j.get("name"), j.get("type"), j.find("parent").get("link"), j.find("child").get("link"),
                          T, axis / n if n > 0 else axis, lo, hi)
            self.joints[joint.name] = joint
            self._by_child[joint.child] = joint

    def has_link(self, link: str) -> bool:
        return link in self._by_child or any(j.parent == link for j in self.joints.values())

    def limits(self) -> dict[str, tuple[float, float]]:
        return {n: (j.lower, j.upper) for n, j in self.joints.items() if j.movable}

    def chain(self, root: str, tip: str) -> "Chain":
        seq = []
        link = tip
        while link != root:
            if link not in self._by_child:
                raise KeyError(f"no path from {root!r} to {tip!r} (stuck at {link!r})")
            j = self._by_child[link]
            seq.append(j)
            link = j.parent
        return Chain(list(reversed(seq)))


@dataclass
class Frames:
    tip: np.ndarray                                  # 4x4 root->tip
    origins: dict[str, np.ndarray] = field(default_factory=dict)   # joint name -> world origin (3,)
    axes: dict[str, np.ndarray] = field(default_factory=dict)      # movable joint name -> world axis (3,)

    def joint_origin(self, name: str) -> np.ndarray:
        return self.origins[name]


class Chain:
    """Serial chain; q is indexed by `joint_names` (movable joints only, root -> tip order)."""

    def __init__(self, joints: list[Joint]):
        self.joints = joints
        self.movable = [j for j in joints if j.movable]
        self.joint_names = [j.name for j in self.movable]
        self.lower = np.array([j.lower for j in self.movable])
        self.upper = np.array([j.upper for j in self.movable])

    def __len__(self):
        return len(self.movable)

    def fk(self, q) -> Frames:
        q = np.asarray(q, float)
        T = np.eye(4)
        fr = Frames(tip=T)
        k = 0
        for j in self.joints:
            T = T @ j.origin
            fr.origins[j.name] = T[:3, 3].copy()
            if j.movable:
                fr.axes[j.name] = T[:3, :3] @ j.axis
                R = np.eye(4)
                R[:3, :3] = rot_axis(j.axis, q[k])
                T = T @ R
                k += 1
        fr.tip = T
        return fr
