"""Brain node: /humanoid/text (std_msgs/String) -> Agent (RosRobot backend) -> /humanoid/cmd/brain trajectories.

Replies go to /humanoid/reply (String, JSON: reply, outcome, path, claims). Completion comes ONLY from
/humanoid/safety/events; modes only from /humanoid/mode (mode manager). A stop phrase is acted on in the
subscription callback itself (publishes /humanoid/stop immediately), even if the agent thread is busy waiting
for a motion. Teach mode records /humanoid/teleop/target. No LLM yet (rule router); param `llm` reserved.
Feature flags via HUMANOID_FLAGS. Not run yet; agent + RosRobot are host-tested.
"""
import json
import queue
import threading
from pathlib import Path

import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration

from humanoid_brain.agent import Agent
from humanoid_brain.agent.guard import is_stop
from humanoid_brain.agent.ros_backend import RosRobot
from humanoid_brain.motion import MotionLibrary
from humanoid_safety.convert import clip_to_points, sec_to_duration

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class BrainNode(Node):
    def __init__(self):
        super().__init__("brain_node")
        from humanoid_common.flags import load_flags
        self.declare_parameter("library_path", str(Path.home() / ".humanoid/moves.db"))
        self.declare_parameter("confirm_timeout_s", 3.0)
        self.declare_parameter("llm", "none")
        lib = Path(self.get_parameter("library_path").value)
        lib.parent.mkdir(parents=True, exist_ok=True)
        cg = ReentrantCallbackGroup()
        self.p_traj = self.create_publisher(JointTrajectory, "/humanoid/cmd/brain", 5)
        self.p_stop = self.create_publisher(Empty, "/humanoid/stop", 10)
        self.p_mode = self.create_publisher(String, "/humanoid/mode_request", 5)
        self.p_reply = self.create_publisher(String, "/humanoid/reply", 10)
        self.robot = RosRobot(self._pub_traj, lambda: self.p_stop.publish(Empty()),
                              lambda m: self.p_mode.publish(String(data=m)),
                              confirm_timeout_s=self.get_parameter("confirm_timeout_s").value,
                              # deadlines on the clock the robot moves on (sim time in Gazebo; RTF < 1 there)
                              motion_clock=lambda: self.get_clock().now().nanoseconds * 1e-9)
        self.agent = Agent(self.robot, MotionLibrary(lib), llm=None, flags=load_flags())
        self.create_subscription(String, "/humanoid/text", self._on_text, 10, callback_group=cg)
        self.create_subscription(String, "/humanoid/safety/events",
                                 lambda m: self.robot.on_event(json.loads(m.data)), 20, callback_group=cg)
        self.create_subscription(String, "/humanoid/mode", lambda m: self.robot.on_mode(m.data), LATCHED, callback_group=cg)
        self.create_subscription(JointState, "/joint_states",
                                 lambda m: self.robot.on_joint_state(dict(zip(m.name, m.position))), 10, callback_group=cg)
        self.create_subscription(JointState, "/humanoid/teleop/target", self._on_teleop, 10, callback_group=cg)
        # full-body emulator: legs + gated base pose are recorded with the upper body in teach mode
        self.create_subscription(JointState, "/humanoid/legs/target",
                                 lambda m: self.robot.on_legs(dict(zip(m.name, m.position))), 10, callback_group=cg)
        self.create_subscription(JointState, "/humanoid/legs/raw",
                                 lambda m: self.robot.on_legs(dict(zip(m.name, m.position)), raw=True), 10, callback_group=cg)
        from geometry_msgs.msg import PoseStamped
        self.create_subscription(PoseStamped, "/humanoid/base/pose_cmd", self._on_base_pose, 10, callback_group=cg)
        self.create_subscription(PoseStamped, "/humanoid/base/raw", lambda m: self._on_base_pose(m, raw=True), 10,
                                 callback_group=cg)
        # walking on / off: request to the safety node, its latched confirmation back
        from std_msgs.msg import Bool
        self.p_walk = self.create_publisher(Bool, "/humanoid/walk/enable_request", 10)
        self.robot._pub_walk = lambda on: self.p_walk.publish(Bool(data=bool(on)))
        self.create_subscription(Bool, "/humanoid/walk/enabled", lambda m: self.robot.on_walk_enabled(m.data), LATCHED,
                                 callback_group=cg)
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()
        self.get_logger().info("brain node up (rule router, no LLM)")

    def _pub_traj(self, task_id, traj):
        names, pts = clip_to_points(traj)
        msg = JointTrajectory()
        msg.header.frame_id = f"task:{task_id}"
        msg.joint_names = names
        for q, t in pts:
            s, ns = sec_to_duration(t)
            msg.points.append(JointTrajectoryPoint(positions=q, time_from_start=Duration(sec=s, nanosec=ns)))
        self.p_traj.publish(msg)
        self.get_logger().info(f"task {task_id} published ({len(names)} channels, {len(pts)} points)")

    def _on_base_pose(self, m, raw=False):
        import math
        p, o = m.pose.position, m.pose.orientation
        roll = math.atan2(2 * (o.w * o.x + o.y * o.z), 1 - 2 * (o.x * o.x + o.y * o.y))
        yaw = math.atan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y * o.y + o.z * o.z))
        self.robot.on_base_pose(p.x, p.y, p.z, roll, yaw, raw=raw)

    def _on_teleop(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        self.robot.on_camera_joints(t, dict(zip(m.name, m.position)))

    def _on_text(self, m):
        self.get_logger().info(f"text received: {m.data!r}")
        if is_stop(m.data):
            self.robot.stop()            # immediately, even if the worker is waiting on a motion
        self.q.put(m.data)

    def _worker(self):
        while rclpy.ok():
            text = self.q.get()
            try:
                r = self.agent.say(text)
                out = {"text": text, "reply": r.reply, "outcome": r.outcome, "path": r.path, "claims": r.claims}
            except Exception as e:  # noqa: BLE001
                out = {"text": text, "reply": "Internal error; I did nothing.", "outcome": "failed", "error": str(e)}
            self.p_reply.publish(String(data=json.dumps(out)))
            self.get_logger().info(f"{text!r} -> {out['outcome']}: {out['reply']}")
            if out["outcome"] == "done" and out["reply"].startswith("Saved '"):
                try:
                    name = out["reply"].split("'")[1]
                    meta = self.agent.library.load(name).meta
                    self.get_logger().info(f"teach save diagnostics {name!r}: trimmed {meta.get('trimmed_s')}, first moving "
                                           f"{meta.get('first_moving')}, last moving {meta.get('last_moving')}")
                    self.get_logger().info(f"teach save timing {name!r} (INC-0040): {json.dumps(self.robot.rec_timing)}")
                except Exception as e:  # noqa: BLE001
                    self.get_logger().warn(f"teach save diagnostics failed: {e}")


def main():
    rclpy.init()
    node = BrainNode()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
