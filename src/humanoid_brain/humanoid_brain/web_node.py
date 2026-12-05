"""Web dashboard node (flag web_ui, default off; refuses to run with it off). Serves humanoid_brain/web on
HOST:PORT (default 127.0.0.1:8765) with a random token printed once in the URL.
  STOP  -> std_msgs/Empty on /humanoid/stop, published directly (the safety node's own stop input; no LLM, no brain).
  chat  -> std_msgs/String on /humanoid/text (the brain's command path; its guard handles "stop" before any planner).
  state <- /humanoid/mode (latched), /humanoid/safety/events, /humanoid/reply, /joint_states.
  teach list <- the brain's SQLite library, opened read-only."""
from __future__ import annotations

import secrets
import sys
import threading
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, String

from humanoid_brain.web import library_list
from humanoid_brain.web.server import App, make_server
from humanoid_brain.web.state import DashboardState
from humanoid_brain.web.stick import stick_figure
from humanoid_common.flags import load_flags
from humanoid_common.kinematics import URDFModel
from humanoid_common.paths import G1PL_URDF

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class WebNode(Node):
    def __init__(self, flags: dict):
        super().__init__("web_ui")
        self.declare_parameter("host", "127.0.0.1")
        self.declare_parameter("port", 8765)
        self.declare_parameter("library_path", str(Path.home() / ".humanoid/moves.db"))
        self.declare_parameter("public_url_host", "127.0.0.1")
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.model = URDFModel(G1PL_URDF)
        self.state = DashboardState(limits=self.model.limits(), voice=bool(flags.get("web_ui_browser_speech", False)))
        self.p_stop = self.create_publisher(Empty, "/humanoid/stop", 10)
        self.p_text = self.create_publisher(String, "/humanoid/text", 10)
        self.create_subscription(String, "/humanoid/mode", lambda m: self.state.on_mode(m.data), LATCHED)
        self.create_subscription(String, "/humanoid/safety/events", lambda m: self.state.on_event(m.data), 20)
        self.create_subscription(String, "/humanoid/reply", lambda m: self.state.on_reply(m.data), 10)
        self.create_subscription(JointState, "/joint_states", lambda m: self.state.on_joints(m.name, m.position), 5)
        lib = g("library_path")
        token = secrets.token_urlsafe(24)
        app = App(token=token, stop=self.stop, say=self.say, state=self.state.snapshot,
                  library=lambda: library_list(lib),
                  stick=lambda: stick_figure(self.model, self.state.snapshot()["joints"]))
        self.srv = make_server(app, host=g("host"), port=int(g("port")))
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        url = f"http://{g('public_url_host')}:{self.srv.server_address[1]}/?t={token}"
        self.get_logger().info(f"dashboard: {url}")
        print(f"DASHBOARD_URL {url}", flush=True)

    def stop(self):
        self.p_stop.publish(Empty())              # straight to the safety node; nothing else first
        self.state.on_command("STOP", "button")
        self.get_logger().warn("STOP from the dashboard")

    def say(self, text: str):
        self.state.on_command(text, "chat")
        self.p_text.publish(String(data=text))


def main():
    flags = load_flags()
    if not flags.get("web_ui", False):
        print("web_ui flag is off (config/features.yaml): not starting the dashboard", file=sys.stderr)
        sys.exit(2)
    rclpy.init()
    node = WebNode(flags)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.srv.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
