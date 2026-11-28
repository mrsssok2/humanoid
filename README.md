# Real-Time Human-to-Humanoid Motion Retargeting with Voice Control (Unitree G1)

This project extends my [MediaPipe gesture-controlled prosthetic hand](https://github.com/mrsssok2/robotic_prosthetic_hand)
from **one hand to the full body**. The hand project used a webcam and MediaPipe to drive one real robotic hand.
This project uses the same webcam → MediaPipe → UDP pattern to drive a whole simulated humanoid: a Unitree G1
with 31 DoF ("G1+"), running in ROS 2 Jazzy and Gazebo Harmonic. It copies arms, waist, hips and legs, and the
robot's base follows your feet. Typed voice-style commands control it too.

## In 30 seconds
- **Copy me.** A Windows webcam app runs MediaPipe Holistic and streams 3-D landmarks over UDP (port 9871).
  A ROS 2 node retargets them onto the real G1 URDF chains: arms, waist, hip sway, legs, and a base position
  taken from the feet. The result drives `ros2_control` controllers in Gazebo.
- **One safety gate.** Every motion source goes through a single safety node before it reaches the
  controllers: joint limits, speed caps, capsule self-collision and base-pose limits. `stop` beats every other
  input on the same tick.
- **Teach mode.** "Record a move called kick". The move is safety-checked when you save it (unsafe moves are
  refused), stored in SQLite, and replayed through the same safety node. You can list, rename and delete moves.
- **Command mode.** A planner turns a command into **schema-constrained JSON**, and a strict validator checks
  it before any tool runs. `stop` never goes through the LLM. A rule router takes over if the LLM is down.
- **Test-first.** Tests that judge a result are committed before the code they judge. There are 616 host tests,
  and Gazebo checks use thresholds registered before the run. Every root cause goes into an incident log
  ([docs/incidents/incidents.jsonl](docs/incidents/incidents.jsonl), 39 entries).

<p align="center">
  <img src="docs/media/humanoid_copy_me.gif" alt="G1 humanoid in Gazebo copying a person seen by a webcam" width="720">
</p>

*Live webcam session. Left: the G1 in Gazebo. Right: the Windows capture app with the MediaPipe Holistic
skeleton. Motion is **kinematic**: the base is placed, not balanced (see Honest limits).*

## Results
Each result is labelled by where it was measured:
- **Live**: a real webcam and a real person, with the robot in Gazebo.
- **Gazebo**: a scripted, synthetic landmark stream with the robot in Gazebo.
- **Mock**: ROS 2 with mock hardware, no physics.
- **Host**: pure-Python tests, no ROS.

Thresholds were written down before each run (`docs/*_thresholds.yaml`).

| What | Where | Result (measured) | Source |
|---|---|---|---|
| Full-body copy from a webcam (v1) | **Live** | Ran end to end with the full-body flags on. Bridge: 2828 packets received, 0 dropped. Capture → ROS receive p50 65.6 ms, p99 98.7 ms. **No labelled pass/fail test was run.** Two problems found (hip shake moved the base; pelvis stayed upright) led to v2. | [live4/launch.log](docs/results/data/live4/launch.log), INC-0025/0026 |
| Upper-body copy, "raise left hand" | **Live** | **FAIL ×2** under the pre-set rule (upper arm z > 0.3). Sides were correct. 14.6 fps webcam. Safety target → command p50 29 ms, p95 60 ms. | [live1/README.md](docs/results/data/live1/README.md) |
| Full-body emulator v1 (knee lift, leg out, squat, steps, occlusion hold, stop) | **Gazebo** | **11/11** checks. Example: a 0.3 m step left ended 0.06 m from target. | [fullbody1/gazebo/result.json](docs/results/data/fullbody1/gazebo/result.json) |
| Full-body v2 (base from the feet, hip shake ≠ walking, jump, waist twist, pelvis roll) | **Mock** | **7/7**. Hip shake for 6 s: net base motion ≈ 0 m. Jump raised the base 0.17 m. | [fullbody2/mock/result.json](docs/results/data/fullbody2/mock/result.json) |
| Kinematic walking + hand grip | **Gazebo** | **12/12** checks. Stop zeroes the base command in 2 ms. RTF 0.78. | [walk1/gazebo/result.json](docs/results/data/walk1/gazebo/result.json) |
| Leg-stepping animation + hip sway | **Gazebo** | **16/17. FAIL:** after a right step the legs were 0.036 rad from stand (limit 0.03). | [legs1/gazebo/result.json](docs/results/data/legs1/gazebo/result.json) |
| Day-1 stack: stream latency, safety gate, stop, built-in clips | **Gazebo** | Pose stream p95 ≈ 53 ms. Both unsafe trajectories rejected, nothing sent. Stop settled in 0.01 s (limit 0.5 s). 6/6 built-in clips, worst rms 0.04°. | [day1/summary.txt](docs/results/data/day1/summary.txt) |
| Teach mode: record → save → list → play → rename → refuse unsafe → stop during play → delete | **Mock** | **8/8**. Unsafe save refused: "left knee reaches 2.59 rad, above its limit 2.30". After stop, leg speed was 2.5e-7 rad/s. | [teach1/mock_run8/result.json](docs/results/data/teach1/mock_run8/result.json) |
| Voice/command grammar: one intent schema for all modes, stop bypasses the LLM, honest failures | **Host, mock LLM** | 125 tests pass. DEV suite 45/45 (32 benign, 13 attack). The DEV suite is **not held-out**. | `src/humanoid_brain/test/`, `scripts/run_dev_commands.py` |
| All pure-Python tests | **Host** | **616 passed** (2026-11-28) | `.venv/bin/python -m pytest` |

The live-session logs above come from the full-body **v1**. The v2 changes have passed the mock check only.
No labelled live test of v2 has been run yet.

## Architecture

### Live pipeline (camera mode)
```mermaid
flowchart LR
  subgraph Windows
    CAM[Webcam] --> MP[MediaPipe Holistic<br/>body_cam.py]
  end
  MP -- "UDP 9871<br/>HMN1 packets, latest wins" --> BR[landmark_bridge]
  subgraph ROS2["ROS 2 Jazzy (Docker, WSL2)"]
    BR --> RT[Retarget<br/>arms · waist · hip sway · legs]
    BR --> FL[Base from the feet<br/>foot lock + pelvis yaw/roll + jump]
    RT --> SN[Safety node<br/>limits · speed · self-collision<br/>base-pose gate · stop wins]
    FL --> SN
    SN --> CT[ros2_control<br/>trajectory controllers]
  end
  CT --> GZ[Gazebo Harmonic<br/>Unitree G1+ 31 DoF]
```

### Teach mode
```mermaid
flowchart LR
  R["'record a move called kick'"] --> REC[Record the user-side stream<br/>raw legs + base]
  REC --> D["'done'"] --> TR[Trim still ends, smooth]
  TR --> SC{Full-body safety check}
  SC -- "joint limit exceeded" --> RF[Refuse:<br/>nothing saved]
  SC -- "speed only" --> SL[Slow down the clip]
  SC -- ok --> SV[(Save to SQLite library)]
  SL --> SV
  SV --> PL["'play kick'"] --> SN[Safety node] --> CT[Controllers]
  ST(["stop"]) -. "wins on the same tick" .-> SN
```

### Voice / command mode
```mermaid
flowchart LR
  U[Utterance] --> STOP{contains 'stop'?}
  STOP -- yes --> SN[Safety node: stop now<br/>no LLM involved]
  STOP -- no --> LLM[LLM planner<br/>schema-constrained JSON]
  LLM --> VAL{Strict validator<br/>known tools · args · ≤ 4 calls · bounds}
  LLM -. "LLM down / no JSON" .-> RR[Rule router fallback]
  RR --> VAL
  VAL -- invalid --> NO[Reply: plan failed checks<br/>nothing executed]
  VAL -- valid --> TOOLS[Tools: copy me · wave/dance · teach ·<br/>walk mode · voice edits]
  TOOLS --> SN2[Safety node] --> CT[Controllers]
  CT -. "confirmed" .-> REPLY[Reply only after<br/>the backend confirms]
```

## Honest limits
- **Walking is kinematic.** The base pose is set in Gazebo (zero-gravity world) from the operator's feet.
  The legs are animated. **Nothing balances.** No dynamics or contact forces are involved, so this is not a
  walking controller.
- **RL balance and locomotion is phase 2, planned and not started.** It would mean a learned policy that
  tracks the retargeted motion with physics on.
- **No real LLM or speech-to-text has run yet.** The planner path is tested with a scripted mock LLM, which
  tests how model output is *handled*, not how well language is *understood*. The rule router (regex) does
  the real language work today. Commands are text. Speech-to-text (faster-whisper) and a local Ollama model
  are planned.
- **Live testing is thin.** Two labelled live tests were run, both on the upper body, and both failed the
  pre-set rule. The full-body live sessions are observations, not scored tests. Glass-to-joint latency has
  not been measured (there is no common clock between Windows and ROS).
- **Simulation only.** Gazebo ran below real time in places (RTF 0.6–0.95). There is no real robot.
- The G1+ model has no finger joints, so hand grip is a 0..1 value only.

## Run it
Host tests (no ROS, no GPU):
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-host.txt
.venv/bin/python -m pytest                     # 616 tests
scripts/fetch_meshes.sh                        # G1 meshes (BSD-3), git-ignored
```
Gazebo checks run in Docker (`docker/ros/`): `scripts/day1_gazebo_checks.sh all`, `scripts/full_body_check.sh`,
`scripts/teach_check.sh`. See [docs/day1_runbook.md](docs/day1_runbook.md). The Windows capture app is in
[windows/](windows/) and described in [docs/bridge.md](docs/bridge.md).

More docs: [plan](docs/plan.md) · [model choice](docs/model_choice.md) · [ROS layer](docs/ros_layer.md) ·
[brain](docs/brain.md) · [walking / hand / full body](docs/walk_hand.md) · [project rules](CLAUDE.md).

## Third-party
Unitree G1 URDF/MJCF/meshes: BSD-3-Clause, © Unitree Robotics (`src/humanoid_description/urdf/upstream/`).
HumanML3D / AMASS / SMPL-derived models are research-only and are never committed here.
