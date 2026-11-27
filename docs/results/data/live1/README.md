# Live webcam "copy me" session 1 (2026-11-27, ~19:35–20:00 IST)

Setup: Gazebo GUI + RViz via WSLg (Docker Desktop, `--service-ports`, UDP 9871), teleop + bridge on, brain off,
day-1 flags (camera_mode on, mirror/hands/torso/head off); Windows `body_cam.py --camera 0 --host 127.0.0.1`,
MediaPipe Holistic complexity 1. Logger: `scripts/live_capture.py` (one 8 s window per test).

| test | result | measured |
|---|---|---|
| 1 raise LEFT hand → robot LEFT arm | FAIL (both attempts) under the pre-set rule "robot upper arm z > 0.3" | attempt 1: L z −0.35, R −0.91 (window started before the hand was up); attempt 2: L −0.46, R −0.52 |
| 2 raise right hand | not run (session ended by the user) | |
| 3 wave | not run | |

What the stages showed during attempt 2 (hand held up): **sides correct** (subject's left wrist at x +0.30,
the subject's left, drives the robot's LEFT arm; the right stays down); the robot reproduces the teleop target
exactly (z −0.48 vs −0.48), so safety + controller are fine. MediaPipe saw a **bent-elbow raise**: left elbow
0.11 m *below* the shoulder, wrist only 0.08 m above it, 0.30 m out to the side. The robot copied that
(upper arm out and down, forearm up). Whether it fails the rule because of the pose (bent elbow) or because
MediaPipe under-estimates the height was not settled: the straight-arm attempt was not run.

Latency / input (attempt 2): 14.6 fps from the webcam, 0 mirrored frames, pose 100% of the window, with brief
stale gaps elsewhere; capture → send p50 63 ms (MediaPipe on the laptop CPU, sender clock); send → ROS receive
p50 3 ms (cross-clock, approximate); safety target → command p50 29 ms / p95 60 ms. Glass-to-joint total not
measured (no common clock). Tracking teleop target vs joint_states (wall clock): rms 0.91° / 4.64°,
max 14.9° / 58.9°, lag 0.24 / 0.34 s; partly the sim running slower than real time (RTF < 1, see day 1).
