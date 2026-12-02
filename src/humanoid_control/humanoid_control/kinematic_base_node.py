"""Kinematic base node (walking MVP, flag camera_walk_kinematic). NOT walking: the base pose is SET, nothing balances.

  in : /humanoid/base/cmd_vel (geometry_msgs/TwistStamped, m/s + rad/s, body frame; published ONLY by the safety node)
  out: TF walk_odom -> pelvis, /humanoid/base/pose (PoseStamped, frame walk_odom)
       Gazebo (param gazebo:=true): /world/<world>/set_pose for <model> at `gz_rate_hz` (gz-transport, in a thread);
       the world must have zero gravity and the URDF no world weld (sim.launch.py kinematic_walk:=true).
Param ground_feet (full-body emulator): the pelvis height follows the measured leg joints so the lower ankle stays on
the floor (kinematic_base.ground_height: a squat lowers the robot). A command older than `cmd_timeout_s` counts as zero (humanoid_control.kinematic_base, host-tested).
"""
import threading
import time

import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped, TwistStamped
from sensor_msgs.msg import JointState
from rclpy.node import Node
from tf2_ros import TransformBroadcaster

from humanoid_control.kinematic_base import BasePose, KinematicBase, ground_height, yaw_to_quat


class KinematicBaseNode(Node):
    def __init__(self):
        super().__init__("kinematic_base_node")
        from humanoid_common.flags import load_flags
        if not load_flags().get("camera_walk_kinematic"):
            raise SystemExit("camera_walk_kinematic flag is off (config/features.yaml / HUMANOID_FLAGS)")
        for n, v in (("z", 0.81), ("cmd_timeout_s", 0.3), ("rate_hz", 50.0), ("gazebo", True), ("world", "kinematic_walk"),
                     ("model", "g1_plus"), ("gz_rate_hz", 30.0), ("ground_feet", False), ("pose_mode", False)):
            self.declare_parameter(n, v)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.kb = KinematicBase(z=g("z"), cmd_timeout_s=g("cmd_timeout_s"))
        self.lock = threading.Lock()
        self.pose = self.kb.step(self._now())
        self.tf = TransformBroadcaster(self)
        self.pub = self.create_publisher(PoseStamped, "/humanoid/base/pose", 10)
        self.create_subscription(TwistStamped, "/humanoid/base/cmd_vel", self._on_cmd, 10)
        self.z_stand, self.z = g("z"), g("z")
        if g("ground_feet"):
            self.create_subscription(JointState, "/joint_states", self._on_js, 20)
        self.pose_mode, self.roll = bool(g("pose_mode")), 0.0
        # version A display (flag rl_stage2_live): the pose_cmd carries the MuJoCo pelvis orientation; set it as is
        # (incl. pitch) instead of rebuilding it from yaw + roll
        self.full_orient = bool(load_flags().get("rl_stage2_live")) and self.pose_mode
        self.quat_full = None
        if self.pose_mode:                                # full-body v2: the safety node's gated pose is SET as is
            self.create_subscription(PoseStamped, "/humanoid/base/pose_cmd", self._on_pose_cmd, 10)
        self.create_timer(1.0 / g("rate_hz"), self._tick)
        self.gz_ok, self.gz_fail = 0, 0
        if g("gazebo"):
            threading.Thread(target=self._gz_loop, daemon=True).start()
        self.create_timer(5.0, lambda: self.get_logger().info(
            f"base x {self.pose.x:+.2f} y {self.pose.y:+.2f} yaw {self.pose.yaw:+.2f}; gz set_pose ok {self.gz_ok} fail {self.gz_fail}"))
        self.get_logger().info("kinematic base up (KINEMATIC MVP: pose set directly, legs locked, no balance)")

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_cmd(self, m):
        with self.lock:
            self.kb.command(self._now(), (m.twist.linear.x, m.twist.linear.y, m.twist.angular.z))

    def _on_js(self, m):
        q = {n: p for n, p in zip(m.name, m.position) if "hip" in n or "knee" in n or "ankle" in n}
        if len(q) == 12:
            self.z = ground_height(q, self.z_stand)

    def _on_pose_cmd(self, m):
        import math
        p, o = m.pose.position, m.pose.orientation
        roll = math.atan2(2 * (o.w * o.x + o.y * o.z), 1 - 2 * (o.x * o.x + o.y * o.y))
        yaw = math.atan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y * o.y + o.z * o.z))
        with self.lock:
            self.pose, self.roll = BasePose(p.x, p.y, p.z, yaw), roll
            if self.full_orient:
                self.quat_full = (o.x, o.y, o.z, o.w)

    def _quat(self, p):
        import math
        if not self.pose_mode:
            return yaw_to_quat(p.yaw)
        if self.full_orient and self.quat_full is not None:
            return self.quat_full
        cr, sr, cy, sy = math.cos(self.roll / 2), math.sin(self.roll / 2), math.cos(p.yaw / 2), math.sin(p.yaw / 2)
        return (cy * sr, sy * sr, sy * cr, cy * cr)                       # Rz(yaw) Rx(roll) as (x, y, z, w)

    def _tick(self):
        with self.lock:
            if self.pose_mode:
                p = self.pose
            else:
                p = self.kb.step(self._now())
                p = self.pose = BasePose(p.x, p.y, self.z, p.yaw)
        q = self._quat(p)
        stamp = self.get_clock().now().to_msg()
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, "walk_odom", "pelvis"
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = p.x, p.y, p.z
        t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = q
        self.tf.sendTransform(t)
        ps = PoseStamped()
        ps.header.stamp, ps.header.frame_id = stamp, "walk_odom"
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = p.x, p.y, p.z
        ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = q
        self.pub.publish(ps)

    def _gz_loop(self):
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.pose_pb2 import Pose
        from gz.transport13 import Node as GzNode
        gz = GzNode()
        srv = f"/world/{self.get_parameter('world').value}/set_pose"
        period = 1.0 / self.get_parameter("gz_rate_hz").value
        model = self.get_parameter("model").value
        while rclpy.ok():
            t0 = time.monotonic()
            p = self.pose
            req = Pose()
            req.name = model
            req.position.x, req.position.y, req.position.z = p.x, p.y, p.z
            req.orientation.x, req.orientation.y, req.orientation.z, req.orientation.w = self._quat(p)
            try:
                ok, rep = gz.request(srv, req, Pose, Boolean, 200)
                ok = ok and rep.data
            except Exception:  # noqa: BLE001
                ok = False
            if ok:
                self.gz_ok += 1
            else:
                self.gz_fail += 1
            time.sleep(max(0.0, period - (time.monotonic() - t0)))


def main():
    rclpy.init()
    node = KinematicBaseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
