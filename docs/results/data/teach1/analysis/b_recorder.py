#!/usr/bin/env python3
"""INC-0035 analysis (b) recorder (passive, inside the mock container): timestamps of operator-side raw legs
(/humanoid/legs/raw), teleop targets (/humanoid/legs/target), gate commands (/leg_trajectory_controller/joint_trajectory),
measured legs (/joint_states) and the gated base pose (/humanoid/base/pose_cmd). Writes JSONL."""
import json
import sys
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory


class R(Node):
    def __init__(self, path):
        super().__init__("inc35_recorder")
        self.f = open(path, "w", buffering=1)
        w = lambda kind, d: self.f.write(json.dumps({"t": time.time(), "k": kind, **d}) + "\n")  # noqa: E731
        self.create_subscription(JointState, "/humanoid/legs/raw", lambda m: w("raw", {"q": dict(zip(m.name, m.position))}), 50)
        self.create_subscription(JointState, "/humanoid/legs/target", lambda m: w("target", {"q": dict(zip(m.name, m.position))}), 50)
        self.create_subscription(JointTrajectory, "/leg_trajectory_controller/joint_trajectory",
                                 lambda m: w("cmd", {"q": dict(zip(m.joint_names, m.points[0].positions))}) if m.points else None, 50)
        self.create_subscription(JointState, "/joint_states", lambda m: w("meas", {"q": {n: p for n, p in zip(m.name, m.position)
                                                                                        if "knee" in n or "hip" in n or "ankle" in n}}), 50)
        self.create_subscription(PoseStamped, "/humanoid/base/pose_cmd",
                                 lambda m: w("base", {"x": m.pose.position.x, "y": m.pose.position.y, "z": m.pose.position.z}), 50)


rclpy.init()
rclpy.spin(R(sys.argv[1]))
