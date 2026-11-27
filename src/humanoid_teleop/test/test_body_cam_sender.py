"""The Windows sender must never produce frames the receiver drops: windows/body_cam.py runs inference on the
UN-flipped image and sends mirrored=False with anatomical left/right (the selfie flip is display-only).
The default teleop rule (pose_input.prepare_pose drops mirrored frames) is NOT relaxed for this.
Host-only: the live camera path needs cv2/mediapipe, so it is checked statically; the send path is exercised
for real with --test-pattern over localhost UDP."""
from __future__ import annotations

import ast
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np

from humanoid_teleop.bridge import protocol as P
from humanoid_teleop.pose_input import prepare_pose

ROOT = Path(__file__).resolve().parents[3]
BODY_CAM = ROOT / "windows/body_cam.py"
L_WRIST, R_WRIST = 15, 16


def test_test_pattern_frames_are_unmirrored_and_accepted():
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(10)
    port = rx.getsockname()[1]
    proc = subprocess.run([sys.executable, str(BODY_CAM), "--test-pattern", "--max-frames", "5", "--fps", "100",
                           "--port", str(port), "--no-window"], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr[-2000:]
    frames = []
    try:
        while len(frames) < 5:
            frames.append(P.decode(rx.recv(2048)))
    finally:
        rx.close()
    for f in frames:
        assert f.mirrored is False
        assert prepare_pose(f.pose_world, f.pose_visibility, f.hands, f.mirrored) is not None   # default: not dropped
        # test pattern moves the subject's RIGHT arm out to the right: MediaPipe x = subject's left, so x < 0
        assert f.pose_world[R_WRIST, 0] < 0 < f.pose_world[L_WRIST, 0]


def _calls(tree, attr):
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == attr]


def test_every_frame_is_sent_with_explicit_mirrored_false():
    tree = ast.parse(BODY_CAM.read_text())
    calls = _calls(tree, "LandmarkFrame")
    assert len(calls) == 2                      # test pattern + live camera
    for c in calls:
        kw = {k.arg: k.value for k in c.keywords}
        assert "mirrored" in kw and isinstance(kw["mirrored"], ast.Constant) and kw["mirrored"].value is False
        assert len(c.args) <= 8                 # mirrored is not also passed positionally


def test_inference_never_sees_the_flipped_image():
    tree = ast.parse(BODY_CAM.read_text())
    flipped = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and getattr(n.value.func, "attr", "") == "flip":
            flipped |= {t.id for t in n.targets if isinstance(t, ast.Name)}
    assert flipped == {"view"}, flipped         # the flip exists only as the preview image
    for c in _calls(tree, "process"):
        names = {x.id for x in ast.walk(c) if isinstance(x, ast.Name)}
        assert not names & flipped, names
    # the image given to MediaPipe is a colour conversion of the raw camera frame
    src = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            src[n.targets[0].id] = n.value
    (proc,) = _calls(tree, "process")
    arg = proc.args[0].id
    v = src[arg]
    assert getattr(v.func, "attr", "") == "cvtColor" and v.args[0].id == "frame"
