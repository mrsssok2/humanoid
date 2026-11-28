"""Teleop node: /humanoid/human_pose (HumanPose) -> Retargeter -> /humanoid/teleop/target (JointState).

The target goes to the safety node (stream gate), never to a controller. header.stamp of the target is the
HumanPose receive stamp, so the safety node can drop stale targets and measure latency. Feature flags:
camera_mode (required), camera_mirror / camera_use_torso / camera_use_head / camera_use_hands (options).
Frames flagged `mirrored` (flipped before inference) are dropped unless camera_unflip_mirrored_frames is on
(humanoid_teleop.pose_input), so a flipping sender can never swap the robot's arms.
Flag camera_hand_grip: hand open/close 0..1 per side (retarget.hand_grip, smoothed, held while a hand is not
visible) on /humanoid/teleop/hand_grip (JointState, names left_hand_grip / right_hand_grip; a side never seen is
omitted). G1+ has no finger joints, so this drives nothing on the robot (published only; logged at start).
Flag camera_hip_sway: the waist joints of the target come from retarget.sway (operator hip yaw / roll + trunk lean,
calibrated neutral, held on pose loss) instead of the retargeter; the safety node clamps them (safety.yaml).
Flag camera_full_body (KINEMATIC full-body emulator): also the legs (retarget.legs, per-leg visibility hold) ->
/humanoid/legs/target (-> safety LegGate), and the hip sway waist as with camera_hip_sway.
Not run yet; the retargeting core is host-tested (synthetic poses only).
"""
import math

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

from humanoid_interfaces.msg import HumanPose
from humanoid_teleop.pose_input import prepare_pose
from humanoid_teleop.retarget import RetargetConfig, Retargeter


def _arr(points):
    return np.array([[p.x, p.y, p.z] for p in points], float)


class TeleopNode(Node):
    def __init__(self):
        super().__init__("teleop_node")
        from humanoid_common.flags import load_flags
        flags = load_flags()
        if not flags.get("camera_mode"):
            raise SystemExit("camera_mode flag is off (config/features.yaml / HUMANOID_FLAGS)")
        from humanoid_common.paths import G1PL_URDF
        self.declare_parameter("urdf_path", str(G1PL_URDF))
        self.declare_parameter("min_cutoff", 1.0)
        self.declare_parameter("beta", 0.3)
        self.declare_parameter("min_visibility", 0.5)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.rt = Retargeter(RetargetConfig(
            g("urdf_path"), mirror=flags.get("camera_mirror", False), smoothing=True,
            use_torso=flags.get("camera_use_torso", False) or flags.get("camera_full_body", False), use_head=flags.get("camera_use_head", False),
            use_hands=flags.get("camera_use_hands", False), min_visibility=g("min_visibility"),
            min_cutoff=g("min_cutoff"), beta=g("beta")))
        self.pub = self.create_publisher(JointState, "/humanoid/teleop/target", 5)
        self.create_subscription(HumanPose, "/humanoid/human_pose", self._on_pose, 5)
        self.unflip = flags.get("camera_unflip_mirrored_frames", False)
        self.n, self.invalid, self.dropped_mirrored = 0, 0, 0
        self.grip = None
        self.sway, self.sway_R0 = None, None
        self.legs = None
        self.full = bool(flags.get("camera_full_body", False))
        if self.full:
            from geometry_msgs.msg import PoseStamped
            from humanoid_teleop.retarget.foot_lock import FootLock, load_foot_lock_config
            from humanoid_teleop.retarget.legs import LegFollower, load_legs_config
            from humanoid_teleop.retarget.pelvis import PelvisHeight, load_pelvis_config
            self.legs = LegFollower(load_legs_config())
            self.flcfg = load_foot_lock_config()
            self.footlock, self.pheight = FootLock(self.flcfg), PelvisHeight(load_pelvis_config())
            self.footlock_raw = FootLock(self.flcfg)          # user-side base from the RAW legs (teach recording)
            self.base_raw_pub = self.create_publisher(PoseStamped, "/humanoid/base/raw", 5)
            self.R0, self.anchor0 = None, None
            self._ori, self._ori_t = (0.0, 0.0), None
            self.legs_pub = self.create_publisher(JointState, "/humanoid/legs/target", 5)
            self.legs_raw_pub = self.create_publisher(JointState, "/humanoid/legs/raw", 5)   # teach recording
            self.pose_req_pub = self.create_publisher(PoseStamped, "/humanoid/base/pose_request", 5)
            self.get_logger().info("camera_full_body v2: KINEMATIC full-body emulator (legs; base from the FEET; pelvis "
                                   "yaw/roll on the base; waist = chest vs pelvis; jump/squat height)")
        if flags.get("camera_hip_sway", False) and not self.full:
            from humanoid_teleop.retarget.sway import SwayFollower, load_sway_config
            self.sway = SwayFollower(load_sway_config())
            if flags.get("camera_use_torso", False):
                self.get_logger().warn("camera_hip_sway overrides camera_use_torso for the waist joints")
        if flags.get("camera_hand_grip", False):
            from humanoid_teleop.retarget.hand_grip import HandGripFilter, find_hand_joints
            self.grip = HandGripFilter()
            self.grip_pub = self.create_publisher(JointState, "/humanoid/teleop/hand_grip", 5)
            fj = find_hand_joints(g("urdf_path"))
            if not (fj["left"] or fj["right"]):
                self.get_logger().warn("camera_hand_grip: this robot model has NO finger joints (G1+ rubber hands); "
                                       "grip is published on /humanoid/teleop/hand_grip only, it moves nothing")

    def _on_pose(self, m: HumanPose):
        if not m.valid or not m.has_pose or len(m.pose_world) != 33:
            return
        hands = None
        if m.has_left_hand or m.has_right_hand:
            hands = {"left": _arr(m.left_hand) if m.has_left_hand else None,
                     "right": _arr(m.right_hand) if m.has_right_hand else None}
        prep = prepare_pose(_arr(m.pose_world), np.array(m.pose_visibility, float), hands, m.mirrored, self.unflip)
        if prep is None:
            self.dropped_mirrored += 1
            if self.dropped_mirrored in (1, 100) or self.dropped_mirrored % 1000 == 0:
                self.get_logger().warn(f"dropped {self.dropped_mirrored} mirrored frames (sender flips before "
                                       "inference; set camera_unflip_mirrored_frames to accept them)")
            return
        pose, vis, hands = prep
        if self.grip is not None:
            self._publish_grip(m, hands)
        if self.full:
            return self._full_body(m, pose, vis, hands)
        sw = None
        if self.sway is not None:
            sw = self.sway.update(m.t_capture, pose, vis)
            if sw.waist is None:
                self.sway_R0 = None
            elif self.sway_R0 is None:
                self.sway_R0 = self.rt._R_pelvis.copy()          # operator's pelvis at the sway neutral
        if sw is not None and sw.waist is not None and self.sway_R0 is not None:
            res = self.rt.retarget(pose, visibility=vis, t=m.t_capture, hands=hands, waist=sw.waist, pelvis=self.sway_R0)
        else:
            res = self.rt.retarget(pose, visibility=vis, t=m.t_capture, hands=hands)
        if not (res.valid["left_arm"] or res.valid["right_arm"]):
            self.invalid += 1
            return
        joints = dict(res.joints)
        out = JointState()
        out.header.stamp = m.header.stamp
        out.name = list(joints)
        out.position = [float(v) for v in joints.values()]
        self.pub.publish(out)
        self.n += 1


    def _full_body(self, m, pose, vis, hands):
        """v2: legs in the operator's CURRENT (tilted) pelvis frame, waist = chest vs pelvis, base from the feet."""
        from geometry_msgs.msg import PoseStamped
        from humanoid_teleop.retarget.landmarks import mp_to_robot
        from humanoid_teleop.retarget.pelvis import operator_pelvis_frame, pelvis_yaw_roll, rot_yaw_roll
        from humanoid_teleop.walk import WalkObservation
        P = mp_to_robot(np.asarray(pose, float))
        Rp = operator_pelvis_frame(P)
        if Rp is None:
            return
        res = self.rt.retarget(pose, visibility=vis, t=m.t_capture, hands=hands, pelvis=Rp)
        ls = self.legs.update(m.t_capture, pose, vis, Rp)
        if ls.q is None:
            return
        if self.R0 is None:                                   # neutral set when the legs calibrated
            self.R0 = Rp.copy()
            if m.has_anchor and len(m.anchor) == 4:
                self.anchor0 = WalkObservation(*[float(v) for v in m.anchor])
        yaw, roll = pelvis_yaw_roll(self.R0.T @ Rp)
        yaw_raw, roll_raw = yaw, roll
        # same low-pass as the legs, so the base orientation and the leg angles stay geometrically consistent
        # (unfiltered yaw vs filtered legs swung the planted feet by ~2 cm in the mock hip-shake check)
        k = 1.0 - math.exp(-max(0.0, m.t_capture - self._ori_t) / self.legs.cfg.tau_s) if self._ori_t is not None else 1.0
        self._ori = (self._ori[0] + k * (yaw - self._ori[0]), self._ori[1] + k * (roll - self._ori[1]))
        self._ori_t = m.t_capture
        yaw, roll = self._ori
        Rb = rot_yaw_roll(yaw, roll)
        st = self.footlock.update(ls.q, Rb, 0.0)
        rise = 0.0
        if m.has_anchor and len(m.anchor) == 4 and self.anchor0 is not None:
            rise = self.pheight.update(m.t_capture, WalkObservation(*[float(v) for v in m.anchor]), self.anchor0)
        flight = rise - (st.pos[2] - self.flcfg.stand_z)           # rise the legs do not explain (deadband: safety)
        lm = JointState()
        lm.header.stamp = m.header.stamp
        lm.name, lm.position = list(ls.q), [float(v) for v in ls.q.values()]
        self.legs_pub.publish(lm)
        if len(self.legs.raw) == len(ls.q):
            sr = self.footlock_raw.update(self.legs.raw, rot_yaw_roll(yaw_raw, roll_raw), flight)
            br = PoseStamped()
            br.header.stamp, br.header.frame_id = m.header.stamp, "walk_odom"
            br.pose.position.x, br.pose.position.y, br.pose.position.z = sr.pos
            c2, s2, cy2, sy2 = math.cos(roll_raw / 2), math.sin(roll_raw / 2), math.cos(yaw_raw / 2), math.sin(yaw_raw / 2)
            br.pose.orientation.w, br.pose.orientation.x = cy2 * c2, cy2 * s2
            br.pose.orientation.y, br.pose.orientation.z = sy2 * s2, sy2 * c2
            self.base_raw_pub.publish(br)
            lr = JointState()
            lr.header.stamp = m.header.stamp
            lr.name, lr.position = list(self.legs.raw), [float(v) for v in self.legs.raw.values()]
            self.legs_raw_pub.publish(lr)
        pr = PoseStamped()
        pr.header.stamp, pr.header.frame_id = m.header.stamp, "walk_odom"
        # x, y unused: the safety node takes the base xy / floor height from the foot lock on the MEASURED legs
        pr.pose.position.x, pr.pose.position.y, pr.pose.position.z = 0.0, 0.0, flight
        cr, sr, cy, sy = math.cos(roll / 2), math.sin(roll / 2), math.cos(yaw / 2), math.sin(yaw / 2)
        pr.pose.orientation.w, pr.pose.orientation.x = cy * cr, cy * sr
        pr.pose.orientation.y, pr.pose.orientation.z = sy * sr, sy * cr
        self.pose_req_pub.publish(pr)
        if res.valid["left_arm"] or res.valid["right_arm"]:
            out = JointState()
            out.header.stamp = m.header.stamp
            out.name = list(res.joints)
            out.position = [float(v) for v in res.joints.values()]
            self.pub.publish(out)
            self.n += 1

    def _publish_grip(self, m, hands):
        st = self.grip.update(m.t_capture, hands)
        out = JointState()
        out.header.stamp = m.header.stamp
        for side in ("left", "right"):
            if st[side].value is not None:
                out.name.append(f"{side}_hand_grip")
                out.position.append(float(st[side].value))
                out.velocity.append(1.0 if st[side].held else 0.0)      # 1 = held (hand not visible)
        if out.name:
            self.grip_pub.publish(out)


def main():
    rclpy.init()
    node = TeleopNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
