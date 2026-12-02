"""Landmark-stream recording rows for webcam dry runs (flag rl_dryrun_record_landmarks, default off; INC-0071).
The rows are the operator's BODY DATA: written only under the git-ignored rl_runs/ folder, never committed.
Pure (no rclpy): pose_row works on any object with the HumanPose fields; tests: test_pose_log.py."""
from __future__ import annotations

from pathlib import Path


def _pts(ps):
    return [[float(p.x), float(p.y), float(p.z)] for p in ps]


def pose_row(m, t_recv: float) -> dict:
    """Every HumanPose field (raw MediaPipe axes), so the full teleop reference can be recomputed offline."""
    return {"t_recv": float(t_recv), "stamp": m.header.stamp.sec + m.header.stamp.nanosec * 1e-9,
            "valid": bool(m.valid), "session": int(m.session), "seq": int(m.seq), "t_capture": float(m.t_capture),
            "t_send": float(m.t_send), "track_ms": float(m.track_ms), "mirrored": bool(m.mirrored),
            "has_pose": bool(m.has_pose), "pose_world": _pts(m.pose_world),
            "pose_visibility": [float(v) for v in m.pose_visibility],
            "has_left_hand": bool(m.has_left_hand), "has_right_hand": bool(m.has_right_hand),
            "hands_world": bool(m.hands_world), "left_hand": _pts(m.left_hand), "right_hand": _pts(m.right_hand),
            "has_anchor": bool(m.has_anchor), "anchor": [float(v) for v in m.anchor]}


def out_path_ok(path) -> bool:
    """True only for a file inside a repo's rl_runs/ folder (git-ignored): some ancestor is named rl_runs and its parent
    holds config/features.yaml (works from the host checkout and the container's ~/humanoid)."""
    p = Path(path).resolve()
    for a in p.parents:
        if a.name == "rl_runs":
            return (a.parent / "config/features.yaml").is_file()
    return False
