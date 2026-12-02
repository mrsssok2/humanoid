"""Stage-2 policy node (version A; flag rl_stage2_live, default off). WALL clock, event-driven: one policy step per sim
state (on RL_SIM_ODOM, the last of the sim's three messages per step), no timer (INC-0068). Tracks the operator only in
camera mode; otherwise (and after a stop) it stands - the gate lets only fresh "stand" targets through then (INC-0067).

  in : RL_SIM_JOINTS (JointState, stock G1 29 joints), RL_SIM_IMU (Imu: pelvis gyro + orientation), RL_SIM_ODOM
       (Odometry: pelvis height, body-frame linear velocity) - the MEASURED state from the MuJoCo sim node
       /humanoid/teleop/target + /humanoid/legs/target (JointState, G1+ retarget of the webcam) and
       /humanoid/base/pose_request (PoseStamped, foot-lock base estimate) - the operator reference
       /humanoid/stop (Empty) - latched stand until a /humanoid/mode message arrives after it
  out: RL_TARGET (JointState, 29 targets, header.frame_id = "track" | "stand" | "off") -> the safety node (RLGate),
       never to an actuator; RL_STATUS (String, JSON)
Cores: humanoid_rl.runtime.{live_obs, live_reference, stage2_policy} (host-tested)."""
import json
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Empty, String

from humanoid_common.flags import enabled
from humanoid_rl.live import topics as T
from humanoid_rl.runtime.frames import gravity_body
from humanoid_rl.runtime.live_obs import LiveObsBuilder, RefFrame, RobotState
from humanoid_rl.runtime.live_reference import base_dt, body_velocity, split_g1plus, walk_xy
from humanoid_rl.runtime.obs_layout import STOCK_G1_JOINTS
from humanoid_rl.runtime.stage2_policy import LivePolicyLoop, Stage2Policy

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class Stage2PolicyNode(Node):
    def __init__(self):
        super().__init__("stage2_policy")
        if not enabled("rl_stage2_live"):
            raise SystemExit("flag rl_stage2_live is off (config/features.yaml): not starting")
        g = lambda n, v: self.declare_parameter(n, v).value  # noqa: E731
        d = json.load(open(g("defaults_json", "")))          # scripts/gen_live_defaults.py (stock G1 defaults / limits)
        if list(d["joints"]) != list(STOCK_G1_JOINTS):
            raise SystemExit("defaults_json joint order differs from STOCK_G1_JOINTS")
        self.default, lo, hi = (np.asarray(d[k], float) for k in ("default_pose", "lo", "hi"))
        self.lo, self.hi = lo, hi
        self.rate, self.stale = g("rate_hz", 50.0), g("stale_timeout_s", 0.3)
        pol = Stage2Policy.from_json(g("policy_json", ""), self.default, lo, hi)
        self.loop = LivePolicyLoop(pol, LiveObsBuilder(self.default, dt=1.0 / self.rate, gait_freq=d["gait_freq"]))
        self.q = self.qd = self.gyro = self.grav = self.linvel = None
        self.z = None
        self.op, self.op_t = {}, None
        self.base, self.base_prev, self.z_first = None, None, None
        self.stop = False
        self.mode = None
        self.pub = self.create_publisher(JointState, T.RL_TARGET, 5)
        self.status = self.create_publisher(String, T.RL_STATUS, 5)
        self.create_subscription(JointState, T.RL_SIM_JOINTS, self._on_js, 5)
        self.create_subscription(Imu, T.RL_SIM_IMU, self._on_imu, 5)
        self.create_subscription(Odometry, T.RL_SIM_ODOM, self._on_odom, 5)
        self.create_subscription(JointState, "/humanoid/teleop/target", self._on_op, 5)
        self.create_subscription(JointState, "/humanoid/legs/target", self._on_op, 5)
        self.create_subscription(PoseStamped, "/humanoid/base/pose_request", self._on_base, 5)
        self.raw_xy, self.raw_t, self.period = None, None, 1.0 / self.rate
        self.t_odom = None
        self.walk_xy_on = enabled("rl_live_walk_xy")
        if self.walk_xy_on:          # operator walking xy from the raw foot-lock base (default off)
            self.create_subscription(PoseStamped, "/humanoid/base/raw", self._on_raw, 5)
        self.create_subscription(Empty, "/humanoid/stop", self._on_stop, 10)
        self.create_subscription(String, "/humanoid/mode", self._on_mode, LATCHED)

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_js(self, m):
        idx = {n: i for i, n in enumerate(m.name)}
        if all(n in idx for n in STOCK_G1_JOINTS):
            self.q = np.array([m.position[idx[n]] for n in STOCK_G1_JOINTS])
            self.qd = np.array([m.velocity[idx[n]] for n in STOCK_G1_JOINTS])

    def _on_imu(self, m):
        o, w = m.orientation, m.angular_velocity
        self.grav, self.gyro = gravity_body(o.w, o.x, o.y, o.z), np.array([w.x, w.y, w.z])

    def _on_odom(self, m):
        v = m.twist.twist.linear
        self.linvel, self.z = np.array([v.x, v.y, v.z]), m.pose.pose.position.z
        t = time.monotonic()
        if self.t_odom is not None and t - self.t_odom > 3 * self.period:            # diagnostics: loop gaps
            self.get_logger().warn(f"sim state gap {(t - self.t_odom) * 1e3:.0f} ms")
        self.t_odom = t
        self._tick()            # event-driven: odom is the last of the sim's three state messages per step (INC-0068)

    def _on_op(self, m):
        self.op.update({n: float(p) for n, p in zip(m.name, m.position)})
        self.op_t = self._now()

    def _on_raw(self, m):
        self.raw_xy, self.raw_t = np.array([m.pose.position.x, m.pose.position.y]), self._now()

    def _on_base(self, m):
        p, o = m.pose.position, m.pose.orientation
        yaw = float(np.arctan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y * o.y + o.z * o.z)))
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        xy = np.array([p.x, p.y])
        if self.walk_xy_on:
            age = float("inf") if self.raw_t is None else self._now() - self.raw_t
            xy = walk_xy(None if self.base is None else self.base[0], self.raw_xy, age, self.stale)
        self.base_prev, self.base = self.base, (xy, yaw, p.z, t)
        if self.z_first is None:
            self.z_first = p.z

    def _on_stop(self, _):
        self.stop = True

    def _on_mode(self, m):
        self.mode = m.data
        if self.loop.stopped:
            self.loop.clear_stop()

    def _reference(self, now):
        if self.mode != "camera":                    # the operator is tracked only in camera mode; else the policy stands
            return None
        if self.op_t is None or now - self.op_t > self.stale or self.base is None or self.base_prev is None:
            return None
        q, _neck = split_g1plus(self.op, self.default, self.lo, self.hi)    # neck: kinematic display path, not here
        (xy0, yaw0, z0, t0), (xy1, yaw1, z1, t1) = self.base_prev, self.base
        v, h, wz = body_velocity(xy0, xy1, yaw0, yaw1, z0, z1, self.z_first, base_dt(t0, t1, self.period))
        return RefFrame(q=q, root_vel=v, height=h, yaw_rate=wz)

    def _tick(self):
        if any(x is None for x in (self.q, self.gyro, self.linvel)):
            return
        now = self._now()
        st = RobotState(q=self.q, qd=self.qd, linvel=self.linvel, gyro=self.gyro, gravity=self.grav)
        stop, self.stop = self.stop, False
        out = self.loop.tick(st, self.z, self._reference(now), stop)
        msg = JointState(name=list(STOCK_G1_JOINTS), position=[float(x) for x in out.q])
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = out.mode
        self.pub.publish(msg)
        self.status.publish(String(data=json.dumps({"mode": out.mode, "status": out.status})))


def main():
    rclpy.init()
    node = Stage2PolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
