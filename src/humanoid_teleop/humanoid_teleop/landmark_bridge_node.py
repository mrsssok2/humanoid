"""ROS 2 node: UDP landmark datagrams from windows/body_cam.py -> /humanoid/human_pose (HumanPose).

    ros2 run humanoid_teleop landmark_bridge --ros-args -p port:=9871

Latest-wins: if several datagrams queue up, only the newest is published. Late, duplicate and
malformed datagrams are counted and logged every `stats_period` s. If nothing arrives for
`stale_timeout` s, one HumanPose with valid=false is published so downstream holds or stops.
Gated by the `camera_mode` feature flag (default off) unless `ignore_flags` is true.
Not run yet (no ROS on the prep host); the protocol and receiver logic are host-tested.
"""
import threading

import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node

from humanoid_interfaces.msg import HumanPose
from humanoid_teleop.bridge.receiver import UdpReceiver


def _points(a):
    return [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in a]


class LandmarkBridge(Node):
    def __init__(self):
        super().__init__("landmark_bridge")
        self.declare_parameter("host", "0.0.0.0")
        self.declare_parameter("port", 9871)
        self.declare_parameter("stale_timeout", 0.5)
        self.declare_parameter("ack_every", 30)
        self.declare_parameter("stats_period", 5.0)
        self.declare_parameter("ignore_flags", False)
        if not self.get_parameter("ignore_flags").value:
            from humanoid_common.flags import enabled
            if not enabled("camera_mode"):
                raise SystemExit("camera_mode flag is off (config/features.yaml); set it or pass ignore_flags:=true")
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.rx = UdpReceiver(g("host"), g("port"), g("stale_timeout"), ack_every=g("ack_every"))
        self.pub = self.create_publisher(HumanPose, "/humanoid/human_pose", 5)
        self._stale_sent = True
        self.create_timer(0.05, self._watchdog)
        self.create_timer(g("stats_period"), lambda: self.get_logger().info(self.rx.tracker.stats.summary()))
        threading.Thread(target=self._loop, daemon=True).start()
        self.get_logger().info(f"listening on udp/{self.rx.port}")

    def _loop(self):
        while rclpy.ok():
            got = self.rx.poll(timeout=0.05)
            if got is None:
                continue
            f, _ = got
            m = HumanPose()
            m.header.stamp = self.get_clock().now().to_msg()
            m.header.frame_id = "mediapipe_world"
            m.valid = True
            m.session, m.seq, m.t_capture, m.t_send, m.track_ms = f.session, f.seq, f.t_capture, f.t_send, f.track_ms
            m.mirrored, m.hands_world = f.mirrored, f.hands_world
            if f.pose_world is not None:
                m.has_pose = True
                m.pose_world = _points(f.pose_world)
                m.pose_visibility = [float(v) for v in f.pose_visibility]
            for side in ("left", "right"):
                h = f.hands[side]
                if h is not None:
                    setattr(m, f"has_{side}_hand", True)
                    setattr(m, f"{side}_hand", _points(h))
            if f.anchor is not None:
                m.has_anchor = True
                m.anchor = [float(v) for v in f.anchor]
            self.pub.publish(m)
            self._stale_sent = False

    def _watchdog(self):
        if not self._stale_sent and self.rx.tracker.is_stale():
            m = HumanPose()
            m.header.stamp = self.get_clock().now().to_msg()
            m.header.frame_id = "mediapipe_world"
            m.valid = False
            self.pub.publish(m)
            self._stale_sent = True
            self.get_logger().warn("landmark stream stale -> published valid=false")


def main():
    rclpy.init()
    node = LandmarkBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.rx.close()
    node.destroy_node()
    rclpy.try_shutdown()
