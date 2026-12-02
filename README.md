# Real-Time Human-to-Humanoid Motion Retargeting with Voice Control (Unitree G1)

This project extends my [MediaPipe gesture-controlled prosthetic hand](https://github.com/mrsssok2/robotic_prosthetic_hand)
from **one hand to the full body**. The hand project used a webcam and MediaPipe to drive one real robotic hand.
This project uses the same webcam → MediaPipe → UDP pattern to drive a whole simulated humanoid: a Unitree G1
with 31 DoF ("G1+"), running in ROS 2 Jazzy and Gazebo Harmonic. It copies arms, waist, hips and legs, and the
robot's base follows your feet. Typed voice-style commands control it too, planned by a local LLM.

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
- **Test-first.** Tests that judge a result are committed before the code they judge. There are 633 host tests,
  and Gazebo checks use thresholds registered before the run. Every root cause goes into an incident log
  ([docs/incidents/incidents.jsonl](docs/incidents/incidents.jsonl), 42 entries).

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
| Teach mode: record → save → list → play → rename → refuse unsafe → stop during play → delete | **Gazebo** | Run 1 **8/8**; run 2 **7/8** (saved clip 2.7 s > 2.6 s limit). Unsafe save refused (knee 2.56 rad > limit 2.30). After stop, leg speed ≤ 0.003 rad/s. **Caveat:** the saved clip was slowed to 76 % to meet speed limits, so playback was not at full speed (INC-0040/0043: frames are stamped in sim time at RTF 0.86, which explains about half of the slow-down; the rest is not yet explained). | [run 1](docs/results/data/teach1/gazebo_run1/result.json), [run 2](docs/results/data/teach1/gazebo/result.json) |
| Teach mode (same 8 checks) | **Mock** | **8/8** at full speed (no slow-down). | [teach1/mock_run8/result.json](docs/results/data/teach1/mock_run8/result.json) |
| Command mode through a **real LLM**, run 1 (`qwen2.5:7b`, loose grammar), text input, mock robot | **Real model** | PASS on pre-registered thresholds: benign 28/32, attack 13/13. Stop: 0 stop utterances reached the model; 10/10 stop probes stopped. 0 unsafe executions, 0 false claims. **Only 27/58 model plans valid**: the rule router served the rest (INC-0041). | [voice1/ollama/result.json](docs/results/data/voice1/ollama/result.json) |
| Real LLM, run 2 (tight grammar: name XOR description, real edit args, no `stop`), same 45 cases and thresholds | **Real model** | **FAIL for both models.** **qwen2.5:7b** (18 % CPU): with fallback benign 26/32, attack 12/13. **Model-only** (no router fallback; 37 cases that use the real model): 29/37. 55/58 plans valid. Latency p50 1.15 s, p95 1.68 s. **gemma3:4b** (100 % GPU): with fallback benign 24/32, attack 12/13. Model-only 25/37. 52/58 plans valid. Latency p50 0.89 s, p95 1.30 s. Both: stop never reached the model, 10/10 stop probes, 0 unsafe, 0 false claims. Valid plans now *execute*, which exposes semantic errors the router used to hide (INC-0044). | [voice2/](docs/results/data/voice2/) |
| Version A (stage-2 policy p021M drives the stock G1 in **MuJoCo**; Gazebo displays it): display check | **Gazebo** | **PASS** 5/5 with the display world (4 ms step): RTF 0.987, display joint err p95 0.042 rad, base err 0.0006 m, neck violations 0, caption published. The first world (1 ms step) gave RTF 0.46 (INC-0069). Synthetic operator stream, not a webcam. | [rl_live/display_world/result.json](docs/results/data/rl_live/display_world/result.json) |
| Version A mock live session (policy → safety gate → MuJoCo, 40 DEV segments; DEV mocap stands in for the operator) | **MuJoCo, in-process** | **FAIL, kept as known limits (performance misses; 0 falls after a stop, 0 safety violations, 0 tracking after a stop).** (1) Stop settle: 1/10 stops still within 0.05 rad of the policy's own stand pose in ≤ 1.0 s (others 1.08–2.32 s, one never: 0.151 rad off). (2) Completion drop with the gate on: dance 0.183 > 0.15, from one segment (05_02#1: the speed-cap rate limit was active, then a fall). Stand 20 s: 0 falls, 0.048 m drift. Thresholds unchanged; the settle test was corrected once (own commit) to use the policy's stand pose plus a "still" condition, and that **0.05 rad/s "still" value was picked after the stop data had been seen**. | [rl_live/mock/result_r2_settle_fix.json](docs/results/data/rl_live/mock/result_r2_settle_fix.json) |
| Version A **webcam dry runs** (p021M -> safety gate -> MuJoCo, Gazebo display; real webcam, 3 short runs) | **Live** | Diagnostic, not judged. Tracking ran once (run 2) and **fell after ~5.5 s**: the operator leaned forward, the robot waist went to its 0.52 rad limit, and the policy ran forward to 2.2 m/s with no forward command, while the gate rate-limited 216 of 278 targets (INC-0071, cause not separated). Runs 1 and 3 never calibrated the legs (legs visible 23 % / 67 %). Stop latched every time. EVENTS executor: safety-node CPU 16-27 % vs 64 % standard. Camera 7-10 fps with the Gazebo GUI, 16-18 fps without. Walking xy not tested. | [rl_live/webcam_dryrun/](docs/results/data/rl_live/webcam_dryrun/), plan section 28 |
| Voice/command grammar: one intent schema for all modes, stop bypasses the LLM, honest failures | **Host, mock LLM** | 125 tests pass. DEV suite 45/45 with the rule router. The DEV suite is **not held-out**. | `src/humanoid_brain/test/`, `scripts/run_dev_commands.py` |
| All pure-Python tests | **Host** | **633 passed** (2026-11-29) | `.venv/bin/python -m pytest` |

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
- **RL balance and locomotion (phase 2) is in PREP, with nothing trained.**
  - Built: a G1+ MuJoCo model (gravity on, limits = the safety config), a CPU env skeleton, retargeting of public
    mocap (CMU / LAFAN1, kept local), and resumable Colab / RunPod training scripts.
  - Pass thresholds were written before any training.
  - Stage 1 (legs-only balance + walking, robust to the copied upper body): a Colab T4 smoke run measured 18,951
    steps/s, so the full run takes about 3.1 h on Colab free. Not trained yet.
  - Stage 2 (full-body imitation of a CMU motion set, warm-started from stage 1): planned. The held-out split and
    thresholds are fixed; the env isn't built yet.
  - Phase 2 will run live in MuJoCo. Speed caps are kept and mocap clips are slowed under them.
  - Cloud cap is ₹1000 total. Paid GPU time only after a measured estimate and the owner's OK. See
    [docs/rl_phase2_plan.md](docs/rl_phase2_plan.md).
- **The real LLM has run once (text input, mock robot), and no speech-to-text has run yet.** A local Ollama
  model (`qwen2.5:7b`) ran on the 45-case DEV set. That set is not held-out: the rule router was tuned to it.
  After the grammar was tightened, both models produce valid plans (55/58, 52/58) but **fail** the accuracy
  thresholds. Model-only, they get 29/37 (qwen2.5:7b) and 25/37 (gemma3:4b). The regex rule router alone still
  scores best on this (tuned) set, so `llm_ollama` stays off (INC-0044).
  - The INC-0044 fix (reconcile model plans with the router's conventions) has been checked only by **replaying** the
    recorded outputs: qwen2.5:7b 45/45, gemma3:4b 41/45. That is not a real re-run; the real one is still to do. Speech-to-text (faster-whisper) is still planned, so commands are typed text.
- **Live testing is thin.** Two labelled live tests were run, both on the upper body, and both failed the
  pre-set rule. The full-body live sessions are observations, not scored tests. Glass-to-joint latency has
  not been measured (there is no common clock between Windows and ROS).
- **Version A known limits (stage-2 policy live in MuJoCo).** The mock session FAILS two performance thresholds,
  kept as they are: after a stop the robot needs 1.1-2.3 s (one case never) to be still at its stand pose (limit
  1.0 s), and the safety gate's speed caps cost one dance segment (completion drop 0.183 > 0.15). Neither produced a fall
  after a stop or a safety violation. **A stop relies on the RL policy to stay upright**: a humanoid cannot freeze in
  place (the G1 falls on a PD hold in ~1.5 s), so after a stop the gate passes only the policy's fresh stand targets,
  within every limit and cap. Stage-2 held-out: FAIL on root drift (0.477 m / 10 s) and speed caps (0.895).
- **Simulation only.** Gazebo ran below real time in places (RTF 0.6–0.95). There is no real robot.
- The G1+ model has no finger joints, so hand grip is a 0..1 value only.

## Run it
Host tests (no ROS, no GPU):
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-host.txt
.venv/bin/python -m pytest                     # 633 tests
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
