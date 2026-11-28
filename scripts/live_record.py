#!/usr/bin/env python3
"""Continuous live-session recorder (runs inside the session container for the whole session):
    python3 scripts/live_record.py OUT.jsonl
One JSON line per HumanPose frame: operator angles computed from the landmarks with the SAME definitions the
full-body emulator uses (pelvis yaw / roll from the hip line incl. tilt; waist = chest vs pelvis: yaw = shoulder-line
vs hip-line twist, roll = lateral bend, pitch = lean), visibility of hips / shoulders / legs, plus the latest robot
waist + leg joints (/joint_states) and base pose command. Analyse with scripts/waist_compare.py.
"""
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/humanoid_teleop"), str(ROOT / "src/humanoid_common")]
from humanoid_interfaces.msg import HumanPose  # noqa: E402
from humanoid_teleop.retarget.landmarks import mp_to_robot  # noqa: E402
from humanoid_teleop.retarget.pelvis import operator_pelvis_frame, pelvis_yaw_roll  # noqa: E402

WAIST = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")


def chest_frame(P):
    y = P[11] - P[12]
    up = 0.5 * (P[11] + P[12]) - 0.5 * (P[23] + P[24])
    y = y / np.linalg.norm(y)
    z = up - np.dot(up, y) * y
    z /= np.linalg.norm(z)
    return np.column_stack([np.cross(y, z), y, z])


def waist_angles(Rp, Rc):
    R = Rp.T @ Rc                                    # = Rz(yaw) Rx(roll) Ry(pitch), as the retargeter decomposes it
    return (float(np.arctan2(-R[0, 1], R[1, 1])), float(np.arcsin(np.clip(R[2, 1], -1, 1))),
            float(np.arctan2(-R[2, 0], R[2, 2])))


class Rec(Node):
    def __init__(self, path):
        super().__init__("live_record")
        self.f = open(path, "a", buffering=1)
        self.js, self.pose_cmd, self.lock = {}, None, threading.Lock()
        self.create_subscription(JointState, "/joint_states", self._js, 50)
        self.create_subscription(PoseStamped, "/humanoid/base/pose_cmd", self._pc, 10)
        self.create_subscription(HumanPose, "/humanoid/human_pose", self._hp, 50)

    def _js(self, m):
        with self.lock:
            self.js.update(zip(m.name, m.position))

    def _pc(self, m):
        p, o = m.pose.position, m.pose.orientation
        self.pose_cmd = [p.x, p.y, p.z, o.x, o.y, o.z, o.w]

    def _hp(self, m):
        row = {"t": time.time(), "valid": m.valid, "has_pose": m.has_pose}
        if m.valid and m.has_pose and len(m.pose_world) == 33:
            P = mp_to_robot(np.array([[p.x, p.y, p.z] for p in m.pose_world]))
            vis = list(m.pose_visibility)
            Rp = operator_pelvis_frame(P)
            if Rp is not None:
                row["op_pelvis_yaw"], row["op_pelvis_roll"] = pelvis_yaw_roll(Rp)
                try:
                    row["op_waist"] = waist_angles(Rp, chest_frame(P))
                except Exception:  # noqa: BLE001
                    pass
            row["vis"] = {"hips": min(vis[23], vis[24]), "shoulders": min(vis[11], vis[12]),
                          "left_leg": min(vis[i] for i in (23, 25, 27, 29, 31)),
                          "right_leg": min(vis[i] for i in (24, 26, 28, 30, 32))}
            if m.has_anchor:
                row["anchor"] = list(m.anchor)
        with self.lock:
            row["robot_waist"] = [self.js.get(n) for n in WAIST]
            row["robot_legs"] = {n: v for n, v in self.js.items() if "hip" in n or "knee" in n or "ankle" in n}
        row["base_pose_cmd"] = self.pose_cmd
        self.f.write(json.dumps(row) + "\n")


def main():
    rclpy.init()
    n = Rec(sys.argv[1])
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
