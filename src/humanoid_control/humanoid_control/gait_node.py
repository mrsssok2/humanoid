"""Gait node: KINEMATIC leg stepping animation (flag walk_leg_animation). NOT walking: nothing balances.

  in : /humanoid/base/cmd_vel (TwistStamped, the safety-gated base velocity; older than cmd_timeout_s counts as 0)
  out: /humanoid/legs/target (JointState, 12 leg joints) at rate_hz -> safety_node LegGate -> leg_trajectory_controller
Core: humanoid_control.gait (host-tested).
"""
import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState

from humanoid_common.joints import LEG_JOINTS
from humanoid_control.gait import Gait, load_gait_config


class GaitNode(Node):
    def __init__(self):
        super().__init__("gait_node")
        from humanoid_common.flags import load_flags
        if not load_flags().get("walk_leg_animation"):
            raise SystemExit("walk_leg_animation flag is off (config/features.yaml / HUMANOID_FLAGS)")
        self.declare_parameter("gait_config", "")
        self.declare_parameter("rate_hz", 50.0)
        self.declare_parameter("cmd_timeout_s", 0.3)
        self.gait = Gait(load_gait_config(self.get_parameter("gait_config").value or None))
        self.v, self.v_t = (0.0, 0.0, 0.0), None
        self.pub = self.create_publisher(JointState, "/humanoid/legs/target", 5)
        self.create_subscription(TwistStamped, "/humanoid/base/cmd_vel", self._on_cmd, 10)
        self.create_timer(1.0 / self.get_parameter("rate_hz").value, self._tick)
        self.get_logger().info("gait node up (KINEMATIC leg animation synced to /humanoid/base/cmd_vel)")

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_cmd(self, m):
        self.v, self.v_t = (m.twist.linear.x, m.twist.linear.y, m.twist.angular.z), self._now()

    def _tick(self):
        now = self._now()
        v = self.v if self.v_t is not None and now - self.v_t <= self.get_parameter("cmd_timeout_s").value else (0.0, 0.0, 0.0)
        q = self.gait.step(now, v)
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(LEG_JOINTS)
        msg.position = [float(q[n]) for n in LEG_JOINTS]
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = GaitNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
