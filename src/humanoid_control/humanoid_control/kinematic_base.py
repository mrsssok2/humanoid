"""Kinematic base integrator for the walking MVP (pure Python). Flag camera_walk_kinematic.

NOT walking: the base pose is integrated from /humanoid/base/cmd_vel (body frame: x forward, y left, wz CCW) and set
directly (Gazebo set_pose in a zero-gravity world; TF walk_odom -> pelvis). The legs stay locked; nothing balances.
A command older than cmd_timeout_s counts as zero, so a dead safety node or a dropped link stops the base.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class BasePose:
    x: float
    y: float
    z: float
    yaw: float


def yaw_to_quat(yaw: float):
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


class KinematicBase:
    def __init__(self, z: float, cmd_timeout_s: float, x: float = 0.0, y: float = 0.0, yaw: float = 0.0):
        self.x, self.y, self.z, self.yaw = float(x), float(y), float(z), float(yaw)
        self.timeout = cmd_timeout_s
        self._cmd, self._cmd_t, self._t = (0.0, 0.0, 0.0), None, None

    def command(self, t: float, v):
        vx, vy, wz = (float(a) for a in v)
        if all(math.isfinite(a) for a in (vx, vy, wz)):
            self._cmd, self._cmd_t = (vx, vy, wz), t
        else:
            self._cmd, self._cmd_t = (0.0, 0.0, 0.0), t

    def velocity(self, t: float):
        if self._cmd_t is None or t - self._cmd_t > self.timeout + 1e-9:
            return (0.0, 0.0, 0.0)
        return self._cmd

    def step(self, t: float) -> BasePose:
        if self._t is not None and t > self._t:
            dt = t - self._t
            vx, vy, wz = self.velocity(t)
            if abs(wz) < 1e-9:                       # straight line in the current heading
                c, s = math.cos(self.yaw), math.sin(self.yaw)
                self.x += (c * vx - s * vy) * dt
                self.y += (s * vx + c * vy) * dt
            else:                                    # exact arc for constant body velocity + yaw rate
                y0, y1 = self.yaw, self.yaw + wz * dt
                self.x += (vx * (math.sin(y1) - math.sin(y0)) + vy * (math.cos(y1) - math.cos(y0))) / wz
                self.y += (-vx * (math.cos(y1) - math.cos(y0)) + vy * (math.sin(y1) - math.sin(y0))) / wz
                self.yaw = y1
        self._t = t if self._t is None else max(self._t, t)
        return BasePose(self.x, self.y, self.z, self.yaw)


_LEG_CHAINS = {}


def ground_height(q_legs: dict, stand_z: float) -> float:
    """Pelvis height so the LOWER ankle is where it is at the stand pose (q = 0) with the pelvis at stand_z (full-body
    emulator, KINEMATIC: no contact physics; a squat lowers the robot, a raised knee keeps the other foot down)."""
    import numpy as np
    if not _LEG_CHAINS:
        from humanoid_common.kinematics import URDFModel
        from humanoid_common.paths import G1PL_URDF
        m = URDFModel(G1PL_URDF)
        for s in ("left", "right"):
            ch = m.chain("pelvis", f"{s}_ankle_roll_link")
            z0 = ch.fk(np.zeros(len(ch.joint_names))).joint_origin(f"{s}_ankle_pitch_joint")[2]
            _LEG_CHAINS[s] = (ch, z0)
    zs, z0s = [], []
    for s, (ch, z0) in _LEG_CHAINS.items():
        q = np.array([float(q_legs.get(n, 0.0)) for n in ch.joint_names])
        zs.append(ch.fk(q).joint_origin(f"{s}_ankle_pitch_joint")[2])
        z0s.append(z0)
    return float(stand_z + min(z0s) - min(zs))
