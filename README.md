# Real-Time Human-to-Humanoid Motion Retargeting with Voice Control (Unitree G1)

This project extends my [MediaPipe gesture-controlled prosthetic hand](https://github.com/mrsssok2/robotic_prosthetic_hand)
from **one hand to the full body**. The same webcam → MediaPipe → UDP pattern drives a simulated Unitree G1 with
31 DoF ("G1+") in ROS 2 Jazzy and Gazebo Harmonic: arms, waist, hips and legs are copied, and the base follows your
feet. Typed commands drive it too (rule router; a local LLM planner exists but stays off). A second track trains
physics-based RL policies (MuJoCo / MJX) that balance and imitate motion, behind the same safety gate.

<p align="center">
  <img src="docs/media/humanoid_copy_me.gif" alt="G1 humanoid in Gazebo copying a person seen by a webcam" width="720">
</p>

*Live webcam session (full-body v1). Left: the G1 in Gazebo. Right: the Windows capture app with the MediaPipe Holistic
skeleton. This motion is **kinematic**: the base is placed, not balanced (see Honest limits).*

## Overview
- **Copy me.** A Windows app runs MediaPipe Holistic and streams 3-D landmarks over UDP 9871. ROS 2 retargets them onto
  the real G1 URDF chains (direction matching): arms, waist, hip sway, legs, and a base position from the feet.
- **One safety gate.** Every motion source (camera, teach replay, commands, RL policy) passes one safety node: joint
  limits, speed caps, capsule self-collision, base-pose limits. `stop` beats every other input of its tick and never
  depends on an LLM. All clamp numbers live in one file (`src/humanoid_safety/config/safety.yaml`).
- **Teach mode.** "Record a move called kick" → safety-checked on save (unsafe moves refused) → SQLite library →
  replayed through the same gate.
- **Command mode.** Schema-constrained JSON plans, a strict validator before any tool runs, a rule router fallback;
  the robot only says it did something after the backend confirms it.
- **RL (phase 2).** Stage 1: legs-only balance and walking under upper-body disturbances. Stage 2: full-body imitation of
  a CMU motion set, warm-started from stage 1. "Version A" runs the stage-2 policy live: MuJoCo physics, Gazebo display.

## Results (measured only)
Where: **Live** = real webcam and person; **Gazebo** = synthetic landmark stream in Gazebo; **Mock** = ROS 2 mock
hardware / in-process loop; **Host** = pure Python; **RL DEV / held-out** = the RL evaluators on CPU or cloud GPU.
Every threshold was written down before its run (`docs/*_thresholds.yaml`, `src/humanoid_rl/eval/`).

### Retargeting, teach mode, safety gate
| What | Where | Result | Source |
|---|---|---|---|
| Full-body emulator v1 (knee lift, leg out, squat, steps, occlusion hold, stop) | Gazebo | **11/11**; a 0.3 m step ended 0.06 m from target | [fullbody1](docs/results/data/fullbody1/gazebo/result.json) |
| Full-body v2 (base from the feet, hip shake ≠ walking, jump, twist, pelvis roll) | Mock | **7/7**; 6 s hip shake → net base ≈ 0 m; jump +0.17 m | [fullbody2](docs/results/data/fullbody2/mock/result.json) |
| Full-body v1 from a webcam | Live | Ran end to end: 2828 packets, 0 dropped; capture → ROS p50 65.6 ms, p99 98.7 ms. **No labelled pass/fail test** | [live4](docs/results/data/live4/launch.log) |
| "Raise left hand" (upper body) | Live | **FAIL ×2** under the pre-set rule; sides correct; 14.6 fps | [live1](docs/results/data/live1/README.md) |
| Kinematic walking + hand grip | Gazebo | **12/12**; stop zeroes the base command in 2 ms; RTF 0.78 | [walk1](docs/results/data/walk1/gazebo/result.json) |
| Leg-stepping animation + hip sway | Gazebo | **16/17** (legs 0.036 rad from stand after a step, limit 0.03) | [legs1](docs/results/data/legs1/gazebo/result.json) |
| Teach mode: record → save → list → play → rename → refuse unsafe → stop → delete | Mock / Gazebo | Mock **8/8** at full speed; Gazebo run 1 **8/8** (clip slowed to 76 %, INC-0040), run 2 7/8 (clip 2.7 s > 2.6 s) | [mock](docs/results/data/teach1/mock_run8/result.json), [run 1](docs/results/data/teach1/gazebo_run1/result.json), [run 2](docs/results/data/teach1/gazebo/result.json) |
| Safety gate: unsafe trajectories, stop, built-in clips | Gazebo | Both unsafe trajectories rejected, nothing sent; stop settled 0.01 s (limit 0.5); unsafe teach save refused (knee 2.56 > 2.30 rad) | [day1](docs/results/data/day1/summary.txt) |
| Command mode, real LLM (text, mock robot) | Host + Ollama | **FAIL** (tight grammar): qwen2.5:7b model-only 29/37, gemma3:4b 25/37; both: stop never reached a model, 0 unsafe, 0 false claims. `llm_ollama` stays off | [voice2](docs/results/data/voice2/) |

### RL (MuJoCo / MJX; DEV = development set, held-out = one shot)
| What | Result | Source |
|---|---|---|
| Stage 1 (legs) v4a, DEV | falls 1/196 **FAIL**, wz error 0.225 **FAIL** (limit 0.20), stand drift 0.239 PASS. Closed with documented limits (in-place turn dead zone) | [plan §21](docs/rl_phase2_plan.md) |
| Stage 1 v4a, held-out | **FAIL**: falls 3/350, vy 0.106, wz 0.246, stand drift 0.913 | [plan §27](docs/rl_phase2_plan.md) |
| Stage 2 p021M (21.8M steps), held-out (1337 segments × 3 seeds) | **FAIL on 2 checks**: root drift 0.477 m/10 s (target 0.30), speed caps 0.895 (target 0). PASS: completion in all 10 categories (0.85–1.00), joint rms 0.175 rad, keypoint 0.071 m, stand 20 s 0 falls | [plan §26](docs/rl_phase2_plan.md) |
| Stage 1 v7 retrain (speed + path rewards) → stage-2 step 0, DEV | **None eligible**: best speed caps 0.879 (needed ≤ 0.469), best root drift 0.447 (needed ≤ 0.367); p021M kept | [section27](docs/results/data/rl_stage2/section27/summary.json), [plan §27](docs/rl_phase2_plan.md) |
| Round 2: p021M fine-tuned **under the safety gate** (Vast RTX 4090) | **Stopped at the first checkpoint** by the pre-registered rule (side_step completion 0.778 → 0.6). Baseline under the gate: gate active on 86.9 % of frames, 1 stand fall; after 5M steps 86.3 % (rule needed ≤ 43.5 %). p021M kept | [plan §29](docs/rl_phase2_plan.md) |
| Round 3: + per-joint penalty on the raw (pre-gate) target speed | **Not adopted**: stopped at the first checkpoint by the pre-registered futility rule (raw over-speed 0.863 → 0.851, needed ≤ 0.820). p021M stays; no round 4 | [round 3](docs/results/stage2_round3.md) |
| Version A display check (p021M in MuJoCo, Gazebo shows it; Gazebo) | **5/5**: RTF 0.987, display joint err p95 0.042 rad | [display_world](docs/results/data/rl_live/display_world/result.json) |
| Version A mock session (40 DEV segments, policy → gate → MuJoCo) | **FAIL**, kept as known limits: stop settle 1.1–2.3 s (limit 1.0), dance completion drop 0.183 (limit 0.15); 0 falls after stop, 0 safety violations | [mock](docs/results/data/rl_live/mock/result_r2_settle_fix.json) |
| Version A webcam dry runs (3 short runs, diagnostic; Live) | Tracking ran once and **fell after ~5.5 s** (operator lean; gate rate-limited 216/278 targets; INC-0071, open). Stop latched every time. Camera 7–10 fps with the Gazebo GUI, 16–18 without | [webcam_dryrun](docs/results/data/rl_live/webcam_dryrun/) |

## Architecture
```mermaid
flowchart LR
  subgraph Windows
    CAM[Webcam] --> MP[MediaPipe Holistic<br/>body_cam.py]
  end
  MP -- "UDP 9871, latest wins" --> BR[landmark_bridge]
  subgraph ROS2["ROS 2 Jazzy (Docker, WSL2)"]
    BR --> RT[Retarget<br/>arms · waist · sway · legs]
    BR --> FL[Base from the feet]
    CMD[Commands / teach replay] --> SN
    RT --> SN[Safety node<br/>limits · speed · self-collision<br/>base-pose gate · stop wins]
    FL --> SN
    RT -. "version A (flag rl_stage2_live)" .-> POL[Stage-2 policy p021M]
    POL --> RLG[RLGate in the safety node]
    RLG --> MJ[MuJoCo physics<br/>stock G1 29 DoF]
    SN --> CT[ros2_control]
  end
  CT --> GZ[Gazebo Harmonic<br/>G1+ 31 DoF]
  MJ -. "display only" .-> GZ
```
Teach and command-mode flows: [docs/brain.md](docs/brain.md); ROS layer: [docs/ros_layer.md](docs/ros_layer.md);
version A / B: [docs/gazebo_policy_plan.md](docs/gazebo_policy_plan.md), [docs/version_b_plan.md](docs/version_b_plan.md).

## How to run
Host tests (no ROS, no GPU):
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-host.txt
.venv/bin/python -m pytest
scripts/fetch_meshes.sh                        # G1 meshes (BSD-3), git-ignored
```
Gazebo checks run in Docker (`docker/ros/`): `scripts/day1_gazebo_checks.sh all`, `scripts/full_body_check.sh`,
`scripts/teach_check.sh` ([docs/day1_runbook.md](docs/day1_runbook.md)). Every Gazebo run takes the shared GPU lock.

**Webcam copy-me with the RL policy (version A, diagnostic):**
1. `scripts/gpu_lock.sh status && docker ps` — the lock must be free and no other container running.
2. `scripts/webcam_net_check.sh` — camera stream check.
3. Windows: `python body_cam.py --camera 0 --host 127.0.0.1` ([windows/](windows/), [docs/bridge.md](docs/bridge.md)); whole body in view.
4. `WALL=1 EVENTS=1 LANDMARKS=1 GUI=false DURATION=120 scripts/rl_webcam_dryrun.sh` — hold still until the legs
   calibrate, then move slowly; a stop is sent 12 s before the end; Ctrl-C releases everything. `LANDMARKS=1` records
   your landmark stream to `rl_runs/` (body data: git-ignored, never committed).

RL training runs only on rented GPUs (`scripts/cloud_run_stage1.sh`, `scripts/cloud_run_stage2.sh`: pre-flight,
measured cost vs a shared ₹1000 cap, two y/N stops), never on the shared laptop GPU.

## Engineering practices
- **Tests before results.** Any test that judges a result is committed before the code or run it judges; a wrong test
  is fixed in its own commit with the reason. Thresholds are pre-registered and never changed to make a run pass.
- **Default-off flags.** Every feature sits behind a flag in `config/features.yaml`, all `false` on `master`
  (enforced by a test).
- **Incident log.** Every root cause found goes into [docs/incidents/incidents.jsonl](docs/incidents/incidents.jsonl)
  (71 records) with evidence and the fix commit.
- **One gate, no numbers in code.** All clamps come from `safety.yaml` (enforced); the RL gate in training reads the
  same file.
- **Shared machine.** One heavy GPU job at a time via a shared lock; long CPU jobs at `nice 19`; cloud spend only after a
  measured projection and the owner's OK.
- **Data hygiene.** Mocap-derived data, weights and body recordings are never committed.

## Honest limits
- **Camera walking is kinematic.** In copy-me mode the base is placed from your feet in a zero-gravity world; nothing
  balances there.
- **The RL policy is not good enough yet.** Stage 1 and stage 2 both FAIL their held-out checks (above). Live, the
  policy fell after ~5.5 s in the one webcam run that tracked; the mock session misses two thresholds. Rounds 2 and 3 (training
  under the gate, then with a raw-speed penalty) were both stopped early and did not show the needed change.
- **Live testing is thin.** Two labelled live tests, both upper-body, both failed; full-body live sessions are
  observations. No labelled live test of full-body v2. Glass-to-joint latency is not measured.
- **The real LLM fails its accuracy thresholds**; command mode runs on the rule router, and the DEV suite is not
  held-out. No speech-to-text has run; commands are typed.
- **Simulation only.** Gazebo ran below real time in places (RTF 0.46–0.99). No real robot. G1+ has no finger joints
  (hand grip is a 0..1 value). Version B (policy on Gazebo's own physics) is a plan only.

## Third-party
Unitree G1 URDF / MJCF / meshes: BSD-3-Clause, © Unitree Robotics (`src/humanoid_description/urdf/upstream/`).
CMU mocap is used locally for training; LAFAN1 (CC BY-NC-ND) and HumanML3D / AMASS-derived data or models are never
committed here.
