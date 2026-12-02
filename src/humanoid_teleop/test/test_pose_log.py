"""Landmark-stream recording for webcam dry runs (user decision 2026-12-02; tests committed BEFORE the code; INC-0071:
the run-2 fall could not be replayed because only derived angles were recorded).
The recording is the operator's BODY DATA: local only, git-ignored (under rl_runs/), never committed, default off.
Spec:
  flag `rl_dryrun_record_landmarks` in config/features.yaml, default false.
  humanoid_teleop.bridge.pose_log (pure, no rclpy):
    pose_row(m, t_recv) -> dict with t_recv, stamp, valid, session, seq, t_capture, t_send, track_ms, mirrored, has_pose,
      pose_world (33 x [x, y, z]), pose_visibility (33), has_left_hand, has_right_hand, hands_world, left_hand,
      right_hand (21 x 3 each, [] when absent), has_anchor, anchor - every HumanPose field, raw MediaPipe axes, so the
      full teleop reference can be recomputed offline;
    out_path_ok(path) -> True only for a path under <repo>/rl_runs/ (git-ignored).
  scripts/record_human_pose.py OUT.jsonl: subscribes /humanoid/human_pose, writes pose_row lines; exits without writing
    when the flag is off or out_path_ok is False.
  scripts/rl_webcam_dryrun.sh: LANDMARKS=1 sets the flag in the run's own flags copy and starts the recorder into
    $OUT/human_pose.jsonl; without LANDMARKS=1 the recorder is not started."""
from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace as NS

import yaml

ROOT = Path(__file__).resolve().parents[3]


def test_flag_default_off():
    assert yaml.safe_load((ROOT / "config/features.yaml").read_text())["rl_dryrun_record_landmarks"] is False


def _msg():
    P = lambda x, y, z: NS(x=x, y=y, z=z)   # noqa: E731
    return NS(header=NS(stamp=NS(sec=5, nanosec=500_000_000)), valid=True, session=7, seq=42, t_capture=1.25,
              t_send=1.26, track_ms=30.5, mirrored=False, has_pose=True,
              pose_world=[P(0.01 * i, -0.02 * i, 0.03) for i in range(33)], pose_visibility=[0.9] * 33,
              has_left_hand=True, has_right_hand=False, hands_world=True,
              left_hand=[P(0.1, 0.2, 0.3)] * 21, right_hand=[], has_anchor=True, anchor=[0.5, 0.6, 0.3, 0.8])


def test_pose_row_keeps_every_field():
    from humanoid_teleop.bridge.pose_log import pose_row
    r = pose_row(_msg(), 100.0)
    assert r["t_recv"] == 100.0 and abs(r["stamp"] - 5.5) < 1e-9 and r["seq"] == 42 and r["session"] == 7
    assert len(r["pose_world"]) == 33 and r["pose_world"][2] == [0.02, -0.04, 0.03]
    assert len(r["pose_visibility"]) == 33 and r["mirrored"] is False and r["valid"] is True
    assert len(r["left_hand"]) == 21 and r["right_hand"] == [] and r["hands_world"] is True
    assert r["anchor"] == [0.5, 0.6, 0.3, 0.8] and r["has_anchor"] is True
    for k in ("t_capture", "t_send", "track_ms", "has_pose", "has_left_hand", "has_right_hand"):
        assert k in r


def test_out_path_only_under_rl_runs():
    from humanoid_teleop.bridge.pose_log import out_path_ok
    assert out_path_ok(ROOT / "rl_runs/live/webcam/20261202T000000Z/human_pose.jsonl")
    assert not out_path_ok(ROOT / "docs/results/data/human_pose.jsonl")
    assert not out_path_ok(Path("/tmp/human_pose.jsonl"))
    assert not out_path_ok(ROOT / "rl_runs/../docs/human_pose.jsonl")


def test_recording_path_is_git_ignored():
    p = "rl_runs/live/webcam/20261202T000000Z/human_pose.jsonl"
    assert subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q", p]).returncode == 0


def test_recorder_checks_flag_and_path():
    src = (ROOT / "scripts/record_human_pose.py").read_text()
    assert 'enabled("rl_dryrun_record_landmarks")' in src and "out_path_ok(" in src and "pose_row(" in src
    assert '"/humanoid/human_pose"' in src


def test_dryrun_script_wiring():
    src = (ROOT / "scripts/rl_webcam_dryrun.sh").read_text()
    assert 'os.environ.get("LANDMARKS") == "1"' in src and "rl_dryrun_record_landmarks=True" in src
    i = src.index("scripts/record_human_pose.py")
    assert "LANDMARKS" in src[max(0, i - 200):i] and "$OUT/human_pose.jsonl" in src[i:i + 120]
