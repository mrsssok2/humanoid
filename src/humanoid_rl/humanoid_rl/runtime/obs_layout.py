"""The policy observation layout, shared by training (G1TrackEnv) and the live loop (pure Python, no JAX).

Stage 1 = Playground G1 joystick `state` (legs env: last_act = the 12 LEG actions); stage 2 appends the reference
features of g1_track_env._ref_features. Order and sizes are checked against the env by test_live_obs.py (JAX parity
test runs under the GPU lock)."""
from __future__ import annotations

from ..disturbance import LEGS, UPPER_BODY

STOCK_G1_JOINTS = tuple(LEGS + UPPER_BODY[:17])        # Playground actuator order: legs, waist, left arm, right arm
NECK_JOINTS = ("neck_yaw_joint", "neck_pitch_joint")   # G1+ only: moved kinematically, never seen by the policy

STAGE1 = (("linvel", 3), ("gyro", 3), ("gravity", 3), ("command", 3), ("joint_pos", 29), ("joint_vel", 29),
          ("last_leg_act", 12), ("phase", 4))
STAGE2 = STAGE1 + (("ref_frames", 87), ("ref_root_vel", 3), ("ref_height", 1), ("ref_yaw_rate", 1), ("last_upper", 17))


def size(layout) -> int:
    return sum(n for _, n in layout)


def slices(layout) -> dict:
    out, i = {}, 0
    for name, n in layout:
        out[name] = slice(i, i + n)
        i += n
    return out
