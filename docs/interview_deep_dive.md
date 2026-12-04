# Interview deep dive: voice-controlled humanoid (Unitree G1, ROS 2 + Gazebo + MuJoCo RL)

Written 2026-12-04 from the code in this repo. Every number below is a committed measurement with a link; where
something failed or was not tested, it says so.

---

## 1. The goal, and why

**Goal:** a person stands in front of a laptop webcam, and a simulated humanoid robot copies their whole body in real
time. The person can also type (later: say) commands such as "record a move called kick", "play kick" or "stop".

**Why:**
- It extends my earlier project, a **prosthetic hand** driven by MediaPipe hand tracking, from one hand to a full body.
  Same idea (camera → landmarks → UDP → robot), much harder robot.
- Teleoperation ("copy me") is how many humanoid labs collect demonstrations. Doing it safely is the hard part: a camera
  is noisy, people move fast, and a humanoid has 31 joints that can hit each other.
- A second goal was to go beyond *kinematic* motion (positions are set directly; nothing balances) to *physics-based*
  motion, using reinforcement learning (RL) to train a policy that balances and imitates motion.

**Robot:** Unitree G1 with 31 degrees of freedom ("G1+": the 29-DoF G1 plus a 2-DoF neck). Simulated in **Gazebo
Harmonic** under **ROS 2 Jazzy** (Docker on WSL2); RL in **MuJoCo / MJX** (MuJoCo Playground).

---

## 2. Folder / package map

The code is split into ROS 2 packages. A rule (tested) keeps them in one direction with **no cycles**:
`common ← teleop / safety / control; brain → safety, teleop; bringup → all`
(`src/humanoid_common/test/test_package_graph.py`, added after INC-0008: a package cycle broke the build).
Another rule: **`rclpy` (ROS) is imported only in `*_node.py` files**, so all the logic is plain Python and testable on a
laptop without ROS (`src/humanoid_bringup/test/test_static_ros_layer.py`).

```mermaid
flowchart LR
  subgraph win["windows/ (Windows, Python 3.11)"]
    BC[body_cam.py<br/>MediaPipe Holistic]
  end
  subgraph teleop[humanoid_teleop]
    PR[bridge/protocol.py<br/>HMN1 packet codec]
    RX[bridge/receiver.py<br/>latest-wins UDP]
    LBN[landmark_bridge_node.py]
    PI[pose_input.py<br/>drop mirrored frames]
    LM[retarget/landmarks.py<br/>axis conversion, once]
    RT[retarget/retargeter.py<br/>arms + waist IK]
    LG[retarget/legs.py · sway.py · pelvis.py]
    TN[teleop_node.py]
  end
  subgraph common[humanoid_common]
    KIN[kinematics.py<br/>URDF FK in numpy]
    FLK[foot_lock.py<br/>base from the feet]
    FLG[flags.py]
    CLP[clip.py]
  end
  subgraph safety[humanoid_safety]
    ARB[arbiter.py<br/>stop wins per tick]
    SG[stream_gate.py]
    TF[trajectory_filter.py]
    BPG[base_pose_gate.py · leg_gate.py · base_gate.py]
    RLG[rl_gate.py]
    CFG[config.py + config/safety.yaml]
    SN[safety_node.py<br/>ONLY publisher to controllers]
  end
  subgraph brain[humanoid_brain]
    GR[agent/graph.py<br/>route→plan→validate→act→respond]
    GU[agent/guard.py · router.py · picker.py · tools.py]
    OL[agent/ollama_llm.py]
    LIB[motion/library.py SQLite · teach.py]
    BN[brain_node.py]
  end
  subgraph control[humanoid_control]
    MM[mode_manager.py]
    KB[kinematic_base.py · gait.py]
  end
  subgraph rl[humanoid_rl]
    ENV[train/g1_legs_env.py · g1_track_env.py]
    S2[stage2/*: reference, warmstart, gate, speedcap]
    RUN[runtime/*: obs, policy MLP, mujoco_sim]
    LIVE[live/*: policy + sim nodes]
  end
  BC -- UDP 9871 --> RX --> LBN --> TN
  PR --- RX
  TN --> PI --> LM --> RT --> KIN
  TN --> LG
  TN -- /humanoid/teleop/target --> SN
  BN --> GR --> GU
  GR --> LIB
  BN -- /humanoid/cmd/brain --> SN
  MM -- /humanoid/mode --> SN
  SN --> ARB
  SN --> SG & TF & BPG & RLG
  CFG --> SN
  SN --> FLK
  SN -- joint_trajectory --> CTRL[ros2_control controllers] --> GZ[Gazebo: G1+]
  LIVE --> RLG
  RUN --> LIVE
```

**Important files, one line each**

| File | What it does |
|---|---|
| `windows/body_cam.py` | Webcam → MediaPipe Holistic → one UDP packet per frame (port 9871). |
| `humanoid_teleop/bridge/protocol.py` | Binary packet format "HMN1": header (seq, capture time), 33 body landmarks, optional hands and a body anchor. |
| `humanoid_teleop/bridge/receiver.py` | Non-blocking UDP receiver; keeps only the **newest** packet (old frames are useless in real time). |
| `humanoid_teleop/landmark_bridge_node.py` | Publishes packets as ROS `HumanPose` messages on `/humanoid/human_pose`. |
| `humanoid_teleop/pose_input.py` | Drops frames flagged "mirrored" so the robot never moves the wrong arm (INC-0007). |
| `humanoid_teleop/retarget/landmarks.py` | The **only** place MediaPipe axes are converted to robot axes (x forward, y left, z up). |
| `humanoid_teleop/retarget/retargeter.py` | Arms + waist + head: landmarks → joint angles by direction-matching IK on the real URDF. |
| `humanoid_teleop/retarget/legs.py`, `sway.py`, `pelvis.py` | Legs, hip sway / lean, pelvis orientation and height. |
| `humanoid_teleop/retarget/one_euro.py` | One Euro filter: smooths jitter without adding lag on fast moves. |
| `humanoid_teleop/teleop_node.py` | Runs the retargeter; publishes joint targets on `/humanoid/teleop/target`. |
| `humanoid_common/kinematics.py` | Small URDF forward-kinematics library in numpy (no ROS). |
| `humanoid_common/foot_lock.py` | Base position from the feet (planted feet stay put; the pelvis follows). |
| `humanoid_common/flags.py` | Reads `config/features.yaml`; every feature is off by default. |
| `humanoid_safety/config.py` + `config/safety.yaml` | All clamp numbers; loading fails closed on any bad value. |
| `humanoid_safety/arbiter.py` | Collects all inputs of one tick; a `stop` in that tick beats everything. |
| `humanoid_safety/stream_gate.py` | Live stream: clamp, rate-limit, hold on self-collision / stale / invalid. |
| `humanoid_safety/trajectory_filter.py` | Whole trajectories (clips, commands): accept or **refuse** (limits, speed, capsule collision). |
| `humanoid_safety/base_pose_gate.py`, `leg_gate.py`, `base_gate.py` | Base pose, leg animation and walking-velocity gates. |
| `humanoid_safety/rl_gate.py` | Gate for the RL policy's 29 targets (clamp, rate limit, stop → stand only, fall → freeze). |
| `humanoid_safety/safety_node.py` | The **last gate**: the only node allowed to publish to the controllers. |
| `humanoid_control/mode_manager.py` | Which source may drive the robot: idle / camera / teach / command. |
| `humanoid_brain/agent/graph.py` | Command agent as a state machine: route → plan → validate → act → respond. |
| `humanoid_brain/agent/guard.py` | Stop fast path and unsafe-request refusals, before any planner. |
| `humanoid_brain/agent/router.py` | Deterministic rule router (the fallback and today's default). |
| `humanoid_brain/agent/picker.py`, `tools.py` | Parse model JSON and validate tool calls strictly (never trust the model). |
| `humanoid_brain/agent/ollama_llm.py` | Real local LLM planner (flag `llm_ollama`, off). |
| `humanoid_brain/motion/library.py`, `teach.py`, `recorder.py` | Teach mode: record, clean, save to SQLite. |
| `humanoid_rl/train/g1_legs_env.py` | RL stage 1 env: legs-only balance + walking under random upper-body motion. |
| `humanoid_rl/train/g1_track_env.py` | RL stage 2 env: whole-body motion imitation of CMU mocap clips. |
| `humanoid_rl/stage2/warmstart.py` | "Network surgery": stage 2 starts exactly as stage 1 (legs) + zero upper residual. |
| `humanoid_rl/stage2/gate.py`, `speedcap.py` | The safety gate inside training (rounds 2–3) and the speed penalties. |
| `humanoid_rl/runtime/*`, `live/*` | Run the trained policy live: observation builder, MLP, MuJoCo physics node. |
| `scripts/cloud_run_stage{1,2}.sh`, `cloud_preflight.py` | Rented-GPU training with pre-flight, cost check and y/N stops. |

---

## 3. One request, end to end: "you raise your right arm"

1. **Windows, `body_cam.py`.** The webcam frame goes through MediaPipe Holistic → 33 3-D "world" landmarks in metres
   (+ hands). It packs them into one HMN1 datagram with a sequence number and capture time, sends it to UDP 9871.
2. **`receiver.py` → `landmark_bridge_node.py`.** The bridge keeps only the newest packet and publishes a `HumanPose`
   on `/humanoid/human_pose`. (Live measurement: 2828 packets, 0 dropped; capture → ROS p50 65.6 ms.)
3. **`teleop_node.py` → `pose_input.py`.** A frame marked as mirrored (flipped before inference) is dropped, because
   its left/right labels are swapped.
4. **`landmarks.py`.** Axes are converted once: MediaPipe (x right, y down, z toward camera negative) → robot (x forward,
   y left, z up).
5. **`retargeter.py`.** Torso: chest frame vs pelvis frame → waist yaw/roll/pitch (clipped). Right arm: the target
   directions of upper arm, forearm and hand are computed in the robot's *actual* torso frame; damped-least-squares IK
   on the 7-DoF URDF arm finds joint angles that point the robot's segments the same way. One Euro filter smooths.
6. **Publish** joint targets on `/humanoid/teleop/target`.
7. **`safety_node.py`, one tick.** `arbiter.py` drains every input of the tick. If a `/humanoid/stop` arrived in the
   same tick, the arm target is discarded. Otherwise `stream_gate.py`: invalid/stale → hold; clamp to joint limits
   (URDF tightened by `safety.yaml`, e.g. elbow ≤ π/2); move at most `cap / rate` per tick; if the new pose puts a
   forearm capsule inside the torso/head capsule → hold the last safe command.
8. **Controllers.** The safety node publishes a short `joint_trajectory` to the ros2_control upper-body controller;
   Gazebo moves the G1's arm. Stats go to `/humanoid/safety/stream_stats`.

**Command path ("play kick"):** `brain_node.py` → `graph.py`: `guard.py` (is it a stop? unsafe?) → planner (rule router,
or the LLM's constrained JSON via `picker.py`) → `tools.py` validates names/arguments → builds the trajectory →
`trajectory_filter.py` checks it (refuse if unsafe) → `/humanoid/cmd/brain` → the same safety node → controllers. The
reply ("Done") is sent only after the backend confirms the motion finished (`tracker.py`: time elapsed AND the measured
joints arrived).

---

## 4. Key design choices

| Choice | Why | Alternative rejected |
|---|---|---|
| **One safety node, the only publisher to controllers** | One place to audit; every source (camera, teach, LLM, RL) gets the same checks | Checks inside each source (easy to forget one) |
| **All clamp numbers in `safety.yaml`, none in code** (tested) | One file to review; "tighten-only" overrides | Constants spread over modules |
| **`stop` wins inside a tick, never via the LLM** | Arrival order inside a tick can't matter; an LLM can be slow or wrong | Process messages in order (a later mode message could undo a stop) |
| **Stream = clamp/hold; trajectory = refuse** | A live stream must keep flowing; a saved clip can simply be rejected | Refusing stream frames (robot freezes and jerks) |
| **Direction-matching IK, not position matching** | Human and robot limbs have different lengths; directions transfer, positions don't | Scaling human positions to robot size (distorts poses) |
| **Arm targets in the robot's *actual* (clipped) torso frame** | When the waist hits a limit the arms still point the right way in the world (INC-0023) | Arms relative to the human torso |
| **Base from the feet (foot lock)** | Hip shaking over planted feet should not walk the robot (INC-0025) | Base from the hip centre (v1: shaking walked) |
| **UDP, latest-wins** | Real time: a late frame is worse than a dropped one | TCP / queues (head-of-line delay) |
| **Every feature behind a default-off flag** | Turning a feature on is deliberate; `master` is always safe | Branches per feature |
| **Held-out tests and thresholds committed before the run** | Prevents tuning the test to the result | Writing the pass mark after seeing numbers |
| **Pure-Python cores, ROS only in `*_node.py`** | Fast host tests (no ROS, no GPU) | Logic inside ROS callbacks |
| **LLM output = schema-constrained JSON + strict validator + rule-router fallback** | Never execute free text; still works if the model is down | Let the model call tools directly |
| **RL in two stages** (legs balance first, then whole-body imitation, warm-started by network surgery) | Balance is the hard part; stage 2 starts from a policy that already stands | One big end-to-end policy from scratch (slower, collapses more) |
| **RL physics in MuJoCo, Gazebo only displays it (version A)** | The policy runs in the simulator it was trained in | Running it on Gazebo's physics (sim-to-sim transfer risk: version B, a plan) |
| **Training on rented GPUs only, with pre-flight + measured cost + y/N** | Shared 6 GB laptop GPU; ₹1000 total cloud cap | Training locally / open-ended cloud runs |

---

## 5. Main algorithms in simple words

**Direction-matching IK (arms).** For each arm segment *i* (upper arm, forearm, hand) the human gives a unit direction
**d̂ᵢ**. The robot's forward kinematics gives its segment direction **uᵢ(q)** for joint angles **q**. We minimise
E(q) = Σᵢ wᵢ ‖uᵢ(q) − d̂ᵢ‖² + (small pull toward the previous frame).
Each step is a damped least-squares (Levenberg–Marquardt) update: Δq = (JᵀJ + λI)⁻¹ Jᵀ e, with λ = 1e-3, the
Jacobian J computed analytically from the joint axes, then **q** is projected into the joint limits. Up to 30
iterations, warm-started from the last frame; if the warm start is poor, several seeds are tried and the best kept.

**Waist.** The G1 waist is Rz·Rx·Ry with no offsets, so yaw/roll/pitch come exactly from the chest frame expressed in
the pelvis frame (rotation-matrix to Euler angles), then clipped.

**One Euro filter.** A low-pass filter whose cutoff rises with speed: cutoff = f_min + β·|ẋ|. Slow motion → low cutoff
(no jitter); fast motion → high cutoff (little lag).

**Foot lock (base from the feet).** A foot whose ankle is not raised more than `lift_m` above the other is "down" and
keeps its world xy. Pelvis xy = mean over down feet of (locked foot xy − foot offset from leg FK). A lifted foot that
lands is re-locked where it is (a step). Height: lower ankle at standing height, plus a jump term when the pelvis rises
more than the legs explain.

**Stream gate, per tick.** c = clip(target, lo, hi); then q_new = q_last + clip(c − q_last, −cap·dt, +cap·dt); if q_new
collides (capsules: segment-to-segment distance < r₁ + r₂) → keep q_last.

**Capsule self-collision.** Each link is a line segment with a radius. Two capsules collide if the shortest distance
between their segments is below the sum of radii (closed-form segment–segment distance).

**RL (PPO).** The policy is a neural network (MLP 512-256-128) mapping an observation (joint angles and speeds,
gravity direction, IMU, command, and — stage 2 — reference frames t, t−1, t−2: 195 numbers) to joint targets, 50 Hz.
PPO (Brax) runs thousands of parallel simulations on a GPU and nudges the network toward actions with higher reward,
with a clipped update so it never changes too much at once. Rewards: stage 1 = track the commanded velocity, stay up,
smooth actions; stage 2 = match the reference joints (exp(−‖q − q_ref‖²/σ²)), key-body positions, height, root path,
minus penalties (e.g. over-speed).

**Warm start by network surgery.** Stage 2 has more inputs and outputs than stage 1. New input weights are zero
(hidden layer unchanged), the 12 leg outputs are copied, the 17 new upper-body outputs start at zero. So at step 0 the
stage-2 policy *is* the stage-1 policy plus an exact kinematic copy of the reference arms.

**Bounded penalties.** A penalty that can grow without limit made "dying early" the best strategy (INC-0066), so later
penalties are bounded: 1 − exp(−excess/σ) ∈ [0, 1).

---

## 6. Measured results (committed numbers only)

**Copy-me, teach, safety, commands** (Gazebo = synthetic landmark stream; Mock = no physics; Live = real webcam)

| What | Where | Result |
|---|---|---|
| Full-body emulator v1 | Gazebo | 11/11 checks ([result](results/data/fullbody1/gazebo/result.json)) |
| Full-body v2 (base from feet) | Mock | 7/7; 6 s hip shake → net base ≈ 0 m ([result](results/data/fullbody2/mock/result.json)) |
| Kinematic walking + grip | Gazebo | 12/12; stop zeroes the base command in 2 ms ([result](results/data/walk1/gazebo/result.json)) |
| Teach mode | Mock / Gazebo | 8/8 mock; Gazebo 8/8 (clip slowed to 76 %) and 7/8 ([teach1](results/data/teach1/)) |
| Safety filter | Gazebo | both unsafe trajectories rejected; stop settled in 0.01 s ([day1](results/data/day1/summary.txt)) |
| Full-body v1 from a webcam | Live | ran end to end, 0 packets dropped; **no labelled pass/fail test** ([live4](results/data/live4/launch.log)) |
| "Raise left hand" | Live | **FAIL ×2** under the pre-set rule ([live1](results/data/live1/README.md)) |
| Real LLM command mode | DEV suite (not held-out) | **FAIL**: qwen2.5:7b 29/37, gemma3:4b 25/37 model-only; stop never reached a model; 0 unsafe ([voice2](results/data/voice2/)) |

**RL — DEV** (development set, seen while tuning)

| What | Result |
|---|---|
| Stage 1 v4a | falls 1/196 FAIL, yaw-rate error 0.225 FAIL (limit 0.20), stand drift 0.239 PASS ([plan §21](rl_phase2_plan.md)) |
| Stage 2 round 1, full 202M run | FAIL: balance collapse, completion 0.00–0.33 (INC-0066) ([plan §24](rl_phase2_plan.md)) |
| Stage 2 round 1, p021M (20M pilot, selected) | 10/10 categories close; FAIL root drift 0.555, speed caps 0.895 ([plan §25](rl_phase2_plan.md)) |
| Stage 2 round 2 (under the gate) | not adopted: stopped at STOP 1 ([plan §29](rl_phase2_plan.md)) |
| Stage 2 round 3 (+ raw-speed penalty) | not adopted: futility stop, raw over-speed 0.863 → 0.851 ([round 3](results/stage2_round3.md)) |
| Version A mock session | FAIL: stop settle 1.1–2.3 s (limit 1.0), dance drop 0.183 (limit 0.15); 0 falls after stop ([mock](results/data/rl_live/mock/result_r2_settle_fix.json)) |

**RL — held-out** (used once)

| What | Result |
|---|---|
| Stage 1 v4a | FAIL: falls 3/350, vy 0.106, yaw rate 0.246, stand drift 0.913 ([plan §27](rl_phase2_plan.md)) |
| Stage 2 p021M | FAIL on 2 checks: root drift 0.477 (target 0.30), speed caps 0.895 (target 0); PASS completion 0.85–1.00 in all 10 categories, stand 0 falls ([plan §26](rl_phase2_plan.md)) |

---

## 7. Major bugs (from `docs/incidents/incidents.jsonl`, 71 records)

| ID | Symptom | Root cause | Fix / test |
|---|---|---|---|
| INC-0007 | A flipped camera image would move the robot's left arm with the user's right | teleop ignored the `mirrored` flag (labels swapped) | drop mirrored frames; `test_retarget_sides.py` |
| INC-0008 | `colcon` build: "Unable to order packages topologically" | packages imported each other in circles | moved shared code to `humanoid_common`; `test_package_graph.py` |
| INC-0013 | Every clip: "Internal error; I did nothing." | SQLite connection opened on one thread, used on another | one connection usable from any thread, every method serialised by a lock; `test_library_threads.py` |
| INC-0016/0018 | Tracking error 7° and missing confirmations in Gazebo | wall clock vs sim time (Gazebo ran at 0.6–0.87× real time) | judge tracking and deadlines on the sim clock; `test_ros_backend_clock.py` (INC-0018) |
| INC-0023 | Waist roll stuck at half the target | arms retargeted in the human torso frame; the rolled pose hit the torso capsule | arms in the robot's actual torso frame; `test_retarget_sway_arms.py` |
| INC-0024 | Legs kept moving 0.5–1.5 s after stop | gate held the last *command* while the real leg lagged 0.4 rad | freeze at the *measured* pose; `test_leg_gate.py` |
| INC-0025 | Shaking the hips made the robot walk | base came from the hip centre | base from the feet (foot lock); `test_foot_lock.py` |
| INC-0034 | A deep kick refused for a wrong joint | hip-yaw starting guess ignored the sign of cos(knee + ankle); with the knee folded it flipped by π and the solver found a mirrored solution | sign fix; `test_retarget_legs.py` |
| INC-0044/45 | Valid LLM plans did the wrong thing | the router had been silently replacing invalid plans; once valid, semantic errors executed | `agent/reconcile.py`; `test_inc0044_reconcile.py` |
| INC-0050 | Stage-1 held-out FAIL (drift, turning) | the gait clock keeps running at zero command → it stands by stepping in place | new reward variants; DEV set |
| INC-0055 | Another project's Gazebo slowed to 0.19× | my CPU RL replays used every core at normal priority | process rule: `nice -n 19`, check the lock first |
| INC-0066 | Stage-2 full run collapsed (completion → 0) | unbounded speed penalty: every step alive cost reward, so PPO learned to end episodes early | bounded penalty; `test_stage2_speedcap_bounded.py` |
| INC-0067 | Policy "fallen" in the ROS loop, fine in-process | sim stepped before the gate passed any command; the G1 falls on a PD hold in ~1.5 s | sim waits for the first command; stand-only gate after stop; `test_rl_gate_live.py` |
| INC-0068 | 2-tick action delay in the loop | each node on its own 50 Hz timer | event-driven chain (one step per sim state) |
| INC-0069 | Gazebo at RTF 0.08 / 0.46 | 1 ms physics step with a 31-DoF display robot | display world with a 4 ms step (RTF 0.987) |
| INC-0070 | RL gate fallback at start-up | rclpy's default executor too slow on a loaded CPU | EventsExecutor (CPU 16–27 % vs 64 %) |
| INC-0071 (open) | G1 fell ~5.5 s after live tracking started | partial: operator lean + gate rate-limited 216/278 policy targets the policy never trained with | rounds 2–3 tried training under the gate: not adopted |

Many records are **wrong tests** (e.g. INC-0001, 0002, 0005, 0019, 0020): each was fixed in its own commit with the
reason, never by loosening a threshold.

---

## 8. Open limits and future work

**Limits**
- Camera copy-me is **kinematic**: the base is placed, nothing balances.
- The RL policy fails held-out (root drift, speed caps) and fell in the one live webcam run that tracked (INC-0071).
- Live testing is thin: two labelled live tests, both failed; glass-to-joint latency not measured.
- Commands are typed; the real LLM fails its thresholds on a non-held-out DEV suite.
- Simulation only; no finger joints.

**Future work**
- A policy that respects the speed caps by design (rate limits inside the policy, longer training), then the version A
  mock and live tests again.
- Version B: run the policy on Gazebo's own physics ([plan](version_b_plan.md)).
- Speech-to-text, a held-out command suite, labelled live tests of full-body v2.

---

## 9. Likely interview questions

1. **Why not send the human's joint positions straight to the robot?** Limb lengths and joint layouts differ; matching
   segment *directions* with IK on the real URDF transfers the pose without distortion.
2. **How do you make sure nothing unsafe reaches the robot?** One safety node is the only publisher to the
   controllers; every source passes it; all limits live in one YAML file; a stop in a tick beats everything.
3. **Why does stop never go through the LLM?** The LLM can be slow, down or wrong; stop is matched by plain text rules
   before any planner, and the arbiter applies it in the same tick.
4. **Why UDP and "latest wins"?** In real time an old frame is worse than a missing one; TCP would queue stale data.
5. **How did you handle camera noise?** One Euro filtering, warm-started IK, dropping mirrored frames, and the gate's
   per-tick speed cap.
6. **Why did hip shaking make the robot walk, and how did you fix it?** The base came from the hip centre; now it comes
   from the planted feet (foot lock), so hips can move over still feet.
7. **What is the difference between the stream gate and the trajectory filter?** A live stream must keep flowing, so
   it clamps and holds; a whole trajectory can be refused before anything moves.
8. **How do you trust LLM output?** Constrained JSON decoding, a strict validator (known tools, argument bounds, ≤ 4
   calls), reconciliation with the rule router, and replies only after the robot confirms.
9. **What does "held-out" mean here, and why does it matter?** A test set used once, after the DEV review, so the
   numbers aren't tuned to it. Both RL stages pass much of DEV but fail held-out checks; I report that.
10. **Why two RL stages?** Balance is the hard part; stage 1 learns it, stage 2 starts from it (network surgery) and
    only adds whole-body tracking.
11. **Why did the 202M-step stage-2 run collapse?** An unbounded penalty made each step alive cost reward, so ending
    episodes early was optimal; bounded penalties fixed it (INC-0066).
12. **Why did the policy fall live but not in the mock?** Live, the gate rate-limited most targets (a constraint never
    seen in training) while the operator leaned; training under the gate (rounds 2–3) did not change what it asks for
    enough, so it was not adopted.
13. **How do you avoid fooling yourself with metrics?** Thresholds and tests committed before runs; a wrong test is
    fixed in its own commit; e.g. the gated speed-cap metric is ~0 by construction, so it is reported but never counted.
14. **How did you manage cost and a shared GPU?** A shared lock (one heavy job at a time), `nice 19` for long CPU jobs,
    training only on rented GPUs with a pre-flight check, measured cost vs a ₹1000 cap and y/N stops.
15. **What would you do next?** Make the policy respect the speed caps by design, re-run the version A tests, then try
    Gazebo's own physics; add speech-to-text and labelled live tests.
