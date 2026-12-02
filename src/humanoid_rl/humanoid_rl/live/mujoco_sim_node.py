"""MuJoCo sim node (Gazebo integration version A; flag rl_stage2_live, default off).

MuJoCo (CPU) is the physics of the STOCK G1, using the training env's own exported model (scripts/gen_live_sim_model.py:
G1TrackEnv v4a incl. wrist kp 20). Gazebo only displays (forwarded by the safety node, later).
  in : RL_ACTUATOR (JointState, 29 position targets) - ONLY from the safety node (RLGate); the policy never reaches here.
       Runs freely on the WALL clock at ctrl_dt with the latest command (runtime.mujoco_sim.SimDriver): NO physics before
       the first accepted command (the state is still published, so the policy can act); afterwards the last command is
       held, and joints a command leaves out keep theirs (INC-0067).
  out: RL_SIM_JOINTS (JointState q / qd), RL_SIM_IMU (Imu: pelvis IMU site orientation + gyro), RL_SIM_ODOM (Odometry:
       pelvis position, body-frame linear velocity from the pelvis velocimeter) - the MEASURED state.
Core: humanoid_rl.runtime.mujoco_sim (host-tested)."""
from __future__ import annotations

import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState

from humanoid_common.flags import enabled
from humanoid_rl.live import topics as T
from humanoid_rl.runtime.mujoco_sim import MujocoSim, SimDriver
from humanoid_rl.runtime.obs_layout import STOCK_G1_JOINTS


class MujocoSimNode(Node):
    def __init__(self):
        super().__init__("mujoco_sim")
        if not enabled("rl_stage2_live"):
            raise SystemExit("flag rl_stage2_live is off (config/features.yaml): not starting")
        g = lambda n, v: self.declare_parameter(n, v).value  # noqa: E731
        self.sim = MujocoSim.from_mjb(g("model_mjb", ""), ctrl_dt=g("ctrl_dt", 0.02))
        names = [self.sim.model.joint(self.sim.model.actuator_trnid[i, 0]).name for i in range(self.sim.model.nu)]
        if names != list(STOCK_G1_JOINTS):
            raise SystemExit("model actuator order differs from STOCK_G1_JOINTS")
        self.sim.reset()
        self.drv = SimDriver(self.sim, names)
        self.t_last = None
        self.js = self.create_publisher(JointState, T.RL_SIM_JOINTS, 5)
        self.imu = self.create_publisher(Imu, T.RL_SIM_IMU, 5)
        self.odom = self.create_publisher(Odometry, T.RL_SIM_ODOM, 5)
        self.create_subscription(JointState, T.RL_ACTUATOR, self._on_cmd, 5)
        self.create_timer(self.sim.ctrl_dt, self._tick)
        self._publish()

    def _on_cmd(self, m):
        first = not self.drv.started
        if not self.drv.command(m.name, m.position):
            self.get_logger().warn(f"non-finite actuator command dropped ({self.drv.n_bad})")
        elif first:
            self.get_logger().info("first actuator command: physics running")

    def _tick(self):
        t = time.monotonic()
        if self.t_last is not None and t - self.t_last > 3 * self.sim.ctrl_dt:      # diagnostics: loop gaps
            self.get_logger().warn(f"sim tick gap {(t - self.t_last) * 1e3:.0f} ms")
        self.t_last = t
        self.drv.tick()
        self._publish()

    def _publish(self):
        s = self.sim.state()
        stamp = self.get_clock().now().to_msg()
        js = JointState(name=list(STOCK_G1_JOINTS), position=s.q.tolist(), velocity=s.qd.tolist())
        js.header.stamp = stamp
        self.js.publish(js)
        im = Imu()
        im.header.stamp, im.header.frame_id = stamp, "imu_in_pelvis"
        o = im.orientation
        o.w, o.x, o.y, o.z = (float(v) for v in s.quat)
        w = im.angular_velocity
        w.x, w.y, w.z = (float(v) for v in s.gyro)
        self.imu.publish(im)
        od = Odometry()
        od.header.stamp, od.header.frame_id, od.child_frame_id = stamp, "world", "pelvis"
        p = self.sim.data.qpos
        od.pose.pose.position.x, od.pose.pose.position.y, od.pose.pose.position.z = float(p[0]), float(p[1]), s.pelvis_z
        q = od.pose.pose.orientation
        q.w, q.x, q.y, q.z = (float(v) for v in p[3:7])
        v = od.twist.twist.linear
        v.x, v.y, v.z = (float(x) for x in s.linvel)
        self.odom.publish(od)


def main():
    rclpy.init()
    node = MujocoSimNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
