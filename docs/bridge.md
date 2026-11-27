# Landmark bridge: Windows MediaPipe → WSL / ROS 2

```
Windows: webcam → MediaPipe Holistic → body_cam.py ──UDP :9871 (HMN1 v1, ≤1068 B)──▶ WSL/Docker:
         landmark_bridge node (latest-wins, watchdog) → /humanoid/human_pose (humanoid_interfaces/HumanPose)
         → (stage 3) retarget node → safety → controllers
```

## Why UDP and binary
- **UDP, not WebSocket.** For live teleop the only useful frame is the newest. TCP/WebSocket would
  retransmit and queue stale frames behind a lost one (head-of-line blocking). With UDP a lost frame is
  just skipped. The prosthetic-hand bridge already worked this way on this machine.
- **Binary, not JSON.** Body + 2 hands as JSON with 4 decimals is ~2 KB. That exceeds the 1472 B payload
  of a 1500 MTU, so every frame would be IP-fragmented, and losing one fragment loses the frame. Binary
  float32 is **1068 B max**, a single datagram. Layout: `bridge/protocol.py` docstring.
- **Timestamps.** `t_capture` is when the camera frame was read and `t_send` is set just before `sendto`,
  both Windows wall clock. The receiver adds `t_recv`. Cross-machine latency needs synced clocks, so the
  receiver echoes an ack every 30 frames, and the sender computes the RTT and the clock offset (NTP-style)
  from it.
- **Session id** (random per sender start): a restarted sender resets sequence tracking instead of
  looking like 4 billion late frames.

## Receiver semantics (latest-wins)
`accepted` frames are published. `late` (arrived after a newer one) and `duplicates` are discarded.
`dropped` = never-arrived seqs in the seen range; a late arrival un-counts itself. uint32 seq wraps
using RFC 1982 serial arithmetic. `poll()` drains the socket and returns only the newest frame, so a
burst never builds a backlog. The watchdog publishes `valid=false` once after 0.5 s of silence.

## Measured (Linux host loopback, 2026-11-27; no Windows, no webcam, no ROS)
| run | frames | result |
|---|---|---|
| `body_cam.py --test-pattern` → `landmark_stream.py listen` (the real app send path, 30 fps) | 300 | 300/300 accepted, 0 drop/late/dup; send→recv p50 0.14 ms, p99 0.44 ms; sender RTT 0.38 ms, clock offset −0.03 ms |
| `synth` with impairment: 5 % drop, 3 % reorder (+50 ms), 1 % dup, 5 ms jitter, 20 s @ 30 fps | 600 | injected 33 drops / 5 dups → counted **33 / 5** (exact); 14 late of 16 reordered (2 overtook nothing because the next frame was dropped); send→recv p50 4.1 ms (= injected jitter) |
| record 3 s (10 % drop) → replay | 81 | replay reproduces the recorded gaps (8 dropped, 0 late) |
| pytest `test_bridge_protocol.py` (21 tests, incl. 400-frame impaired loopback vs computed ground truth) | — | pass; loopback p99 1.3 ms |

**Not measured:** Windows→WSL over vEthernet or Docker, real MediaPipe FPS/latency, real loss rates.
These numbers show the protocol and accounting are correct. They say nothing about the real link.

## Known gaps
- Holistic (legacy `mp.solutions`, 0.10.14) gives hand landmarks in **image** space only, not metric
  world. We send them in pixels (`hands_world=false`). Directions and finger curls work; metric hand
  size doesn't. The MediaPipe Tasks HolisticLandmarker (with hand world landmarks) is a possible upgrade,
  but it needs a newer mediapipe and a model download; not evaluated.
- The left/right hand labels from Holistic are expected to be anatomical on an un-flipped image. This
  must be confirmed in the first live run (`windows/README.md` checklist).
- `landmark_bridge_node.py` and `humanoid_interfaces` have not been built (no ROS on the prep host).
- `humanoid_common.flags` (alias `humanoid_bringup.flags`) finds `config/features.yaml` relative to the source tree. In an installed
  colcon workspace, set `HUMANOID_FLAGS=/path/to/features.yaml`.
