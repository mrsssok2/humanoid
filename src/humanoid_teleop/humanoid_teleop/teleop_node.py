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
            use_torso=flags.get("camera_use_torso", False), use_head=flags.get("camera_use_head", False),
            use_hands=flags.get("camera_use_hands", False), min_visibility=g("min_visibility"),
            min_cutoff=g("min_cutoff"), beta=g("beta")))
        self.pub = self.create_publisher(JointState, "/humanoid/teleop/target", 5)
        self.create_subscription(HumanPose, "/humanoid/human_pose", self._on_pose, 5)
        self.unflip = flags.get("camera_unflip_mirrored_frames", False)
        self.n, self.invalid, self.dropped_mirrored = 0, 0, 0
        self.grip = None
        self.sway, self.sway_R0 = None, None
        self.legs = None
        if flags.get("camera_full_body", False):
            from humanoid_teleop.retarget.legs import LegFollower, load_legs_config
            self.legs = LegFollower(load_legs_config())
            self.legs_pub = self.create_publisher(JointState, "/humanoid/legs/target", 5)
            self.get_logger().info("camera_full_body: KINEMATIC full-body emulator (legs + waist + base position)")
        if flags.get("camera_hip_sway", False) or flags.get("camera_full_body", False):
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
        sw = None
        if self.sway is not None:
            sw = self.sway.update(m.t_capture, pose, vis)
            if sw.waist is None:
                self.sway_R0 = None
            elif self.sway_R0 is None:
                self.sway_R0 = self.rt._R_pelvis.copy()          # operator's pelvis at the sway neutral
        if self.legs is not None:
            ls = self.legs.update(m.t_capture, pose, vis, self.sway_R0 if self.sway_R0 is not None else self.rt._R_pelvis)
            if ls.q is not None:
                lm = JointState()
                lm.header.stamp = m.header.stamp
                lm.name = list(ls.q)
                lm.position = [float(v) for v in ls.q.values()]
                self.legs_pub.publish(lm)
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
