"""Mode manager node: /humanoid/mode_request (String) -> ModeManager -> latched /humanoid/mode (String).

Refused requests re-publish the current mode (requesters wait for confirmation of what they asked for, so a
refusal never looks like a success). Leaving an active mode relies on the safety node, which cancels and holds
on every mode change (no extra /humanoid/stop: see _on_request). /humanoid/stop from anyone -> mode idle. Gated per mode by feature flags (HUMANOID_FLAGS). Core host-tested; node not run yet.
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Empty, String

from humanoid_control.mode_manager import ModeManager

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class ModeManagerNode(Node):
    def __init__(self):
        super().__init__("mode_manager")
        from humanoid_bringup.flags import load_flags
        self.declare_parameter("initial_mode", "idle")
        self.mm = ModeManager(load_flags(), initial="idle")
        self.p_mode = self.create_publisher(String, "/humanoid/mode", LATCHED)
        self.create_subscription(String, "/humanoid/mode_request", self._on_request, 10)
        self.create_subscription(Empty, "/humanoid/stop", self._on_stop, 10)
        init = self.get_parameter("initial_mode").value
        if init != "idle":
            self._on_request(String(data=init))
        self.p_mode.publish(String(data=self.mm.mode))

    def _on_request(self, m):
        d = self.mm.request(m.data, motion_running=self.mm.mode != "idle")
        if not d.ok:
            self.get_logger().warn(f"mode request {m.data!r} refused: {d.reason}")
        # "stop_motion" is NOT turned into /humanoid/stop here: this node would receive its own stop and drop to idle,
        # and the safety node could see the new mode before the stop (no ordering across topics) and stay blocked.
        # The safety node already cancels the running task and holds the measured pose on every mode change.
        if "stop_motion" in d.actions:
            self.get_logger().info("leaving an active mode: the safety node cancels and holds on the mode change")
        self.p_mode.publish(String(data=self.mm.mode))
        self.get_logger().info(f"mode = {self.mm.mode}")

    def _on_stop(self, _):
        if self.mm.mode != "idle":
            self.mm.request("idle")
            self.p_mode.publish(String(data="idle"))
            self.get_logger().info("stop -> mode idle")


def main():
    rclpy.init()
    node = ModeManagerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
