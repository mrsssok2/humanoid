# Project 5 plan: voice-controlled humanoid (ROS 2 Jazzy + Gazebo Harmonic)

Status as of 2026-11-27 (prep day; no Docker, Gazebo or GPU used):
- Model chosen: Unitree G1+ (`g1_pl.urdf`, 31 DoF). Reasons in [model_choice.md](model_choice.md).
- Repo skeleton exists: 6 packages, `CLAUDE.md` rules, default-off feature flags with a test.
- Retargeting core done and host-tested: 33 tests, synthetic poses only. Measured accuracy is in
  [retarget_report.md](retarget_report.md).
- Day 2 (light work): Windows→WSL landmark bridge ([bridge.md](bridge.md)), stage-1 description xacro prepared
  offline ([description.md](description.md)), motion clip/edit-op/teach-library core (stages 4 and 6
  logic). 104 host tests in total. Still nothing launched in ROS or Gazebo.
- Day 3 (light work): command-mode brain on a mock robot ([brain.md](brain.md)): agent graph, tools, picker,
  router, T2M stub, offline trajectory safety filter; dev set 45/45 (not held-out). 176 host tests.
- Day 4 (light work): ROS 2 layer written, not built or run ([ros_layer.md](ros_layer.md)): image + compose,
  teleop / brain / mode-manager / safety nodes, sim launch (Gazebo fixed pelvis or mock hardware),
  day-1 check script with pre-registered thresholds. 204 host tests.

## Tech stack
| layer | choice | runs on |
|---|---|---|
| middleware / sim | ROS 2 Jazzy, Gazebo Harmonic, `ros_gz`, `gz_ros2_control`, `ros2_control` | Docker (later) |
| robot | G1+ URDF → our xacro (package:// meshes, primitive collisions, ros2_control, IMU, optional Dex3) | — |
| pose | MediaPipe Pose (world landmarks) + optional MediaPipe Hands | CPU |
| retarget | `humanoid_teleop.retarget` (numpy direction-matching IK + One Euro) | CPU, ~1 ms/frame |
| speech | faster-whisper (`small`/`base`, int8) with push-to-talk | CPU first, GPU optional |
| planner | small local LLM (3–8 B, 4-bit, llama.cpp / Ollama) with JSON-schema constrained output | GPU *or* CPU, never with T2M at once |
| text-to-motion | MoMask or T2M-GPT (pre-trained on HumanML3D), output = 22-joint SMPL skeleton positions | GPU (heavy) |
| safety | `humanoid_safety`: limits, velocity/accel/jerk, self-collision capsules, CoM/support check, rate-limited mux | CPU |
| RL | MuJoCo (`g1_pl.xml`) + PPO (e.g. MuJoCo Playground / rsl_rl style), sim2sim to Gazebo | GPU (heavy) |
| hand link | serial / micro-ROS to the 3D-printed prosthetic's MCU; finger curls in [0, 1] | CPU + USB |

## Stages
Estimates are focused hours for one person, including tests. **G** = needs Gazebo (and so Docker plus
some GPU for rendering). **H** = heavy GPU job (one at a time, CLAUDE.md rule 4).

| # | stage | needs | est. | done when (held-out test / measurement) |
|---|---|---|---|---|
| 0 | Prep: model choice, skeleton, retarget core, plan | host | 3 h | **done today** |
| 1 | Description: xacro around `g1_pl`, package:// meshes, capsule collisions, ros2_control + `gz_ros2_control`, IMU, **fixed-base** arg (pelvis welded) and floating arg, RViz + Gazebo launch | G | 6–8 h | spawns in Gazebo, all 31 joints track a sine at < 2° RMS |
| 2 | Control + safety v1: position controllers, `humanoid_control` command mux (camera / replay / planner), safety filter (limits, vel/acc clamp, self-collision capsules, e-stop topic) | G | 8–10 h | safety unit tests (host) + sim test: arm-through-torso command is blocked |
| 3 | Camera mode live: webcam node → MediaPipe → retarget node → safety → robot; calibration; latency log | G (CPU pose) | 5–6 h | glass-to-joint latency < 150 ms p95, logged; side-by-side video |
| 4 | Teach mode: record joint trajectories from camera mode, trim, name ("call this *salute*"), store as `.npz` + YAML, replay by name with time scaling | G | 4–6 h | record → replay error < 3° RMS in sim |
| 5 | Voice: push-to-talk, faster-whisper, rule-based intents first ("do salute", "stop") | CPU | 4–5 h | command-word accuracy on 50 recorded utterances, measured |
| 6 | Voice editing: deterministic ops on clips: `speed(x)`, `amplitude(x)`, `mask(body_part)` ("only left hand"), `mirror`, `repeat(n)`, `reverse`, `hold(t)`; LLM/grammar maps words → ops | CPU | 5–6 h | op unit tests + 30-phrase parse test set written first |
| 7 | Command mode: LLM planner → plan JSON (library clip / T2M prompt / edit ops) → MoMask/T2M-GPT → SMPL joints → retarget (adapter from 22-joint skeleton to the same direction targets) → safety | **H** + G | 12–16 h | 20 prompts: % that execute without safety rejection, plus a human rating, both reported |
| 8 | Vision commands: Gazebo camera → colour/OWL-ViT-style detection → 3D target → "point at" / "look at" via the existing direction IK | G (+H for open-vocab) | 6–8 h | pointing error < 10° to known boxes in sim |
| 9 | Dance: beat tracking (librosa) → time-warp library/T2M clips to beats, energy → amplitude | CPU (+H for music-to-dance models) | 5–6 h | beat alignment error < 80 ms on 5 tracks |
| 10 | Safety red-team: adversarial voice/LLM prompts (injection, "punch", "spin your head 360°", "as fast as possible"), motion fuzzing, flag-off checks; suite runs in CI-style script | CPU + G | 6–8 h, ongoing | red-team suite committed before fixes; pass rate reported |
| 11 | RL balance: PPO standing/balance policy in MuJoCo with the upper body driven by retargeted/T2M motion as a disturbance, domain randomisation → sim2sim to Gazebo | **H** | 25–40 h | stands 60 s under replayed motion library in MuJoCo *and* Gazebo, push-recovery measured |
| 12 | Prosthetic hand link: finger curls → hand MCU (rate- and range-limited, watchdog), latency and range measured | USB + hardware | 6–8 h | open/fist/point mirrored; latency measured |
| 13 | Finger curl / hand open-close: per-finger curl in [0, 1] (MCP/PIP/DIP angles) + an open/closed state with hysteresis from the 21 MediaPipe hand landmarks (already sent by `body_cam.py`; flag `camera_use_hands`); left/right from anatomical labels. **The G1+ (`g1_pl`) hand is a fixed `rubber_hand` link, with no finger joints**, so on the robot this needs a hand model with joints (e.g. a Dex3-1 / Inspire-style hand added in the xacro, licence checked), or it is shown only as a curl overlay and sent to stage 12. Curls go through the safety node like every other motion (range + rate limits). | CPU (+G for a hand model) | 6–10 h | held-out test on recorded/synthetic hand frames: open / fist / point classified correctly, curls monotonic in the bend angle; live: per-finger curl error vs a reference pose, latency logged |
| 14 | Live walking from body motion: detect stepping / walking in place / body translation from the MediaPipe hips, knees and ankles → a base velocity command (vx, vy, yaw rate), rate-limited and stopped on stale input. **(a) Gazebo, kinematic first:** floating base moved by setting the pose (no balance), leg joints played from a gait generator or the retargeted legs (new leg controllers); shows the loop, not real walking. **(b) Later, MuJoCo + a Unitree G1 locomotion RL policy** (e.g. unitree_rl_gym; licence and the 29- vs 31-DoF mismatch checked first): the velocity command goes in, the policy walks, and the upper body stays on camera / teach input as a disturbance (ties in with stage 11). New flags, default off: `camera_walk_kinematic`, `walk_policy`. Stop always wins: it zeroes the velocity command before anything else. | G, then **H** | (a) 8–12 h, (b) 20–30 h | held-out: synthetic step sequences → expected velocity command, stale input → zero within 0.2 s; (a) commanded vs achieved base path in Gazebo; (b) walks 10 m in MuJoCo without falling, tracks the commanded velocity within a measured error, sim2sim to Gazebo |

Order: 1 → 2 → 3 → 4 → 5 → 6 → 10 (early red-team) → 7 → 8 → 9 → 11 → 12; 13 after 3 (it only needs the hand
landmarks already sent), 14(a) after 3, 14(b) after 11. Stage 12 can run any time
after stage 3, because it only needs the finger curls the retargeter already outputs. Until stage 11,
the robot is **fixed-base** (pelvis welded in Gazebo) or uses a standing PD controller. Every motion is
therefore upper-body only, and the plan does not pretend otherwise.

**Status 2026-11-28 (MVP slices of 13 and 14, see docs/walk_hand.md):** 13: a single open/close grip 0..1 per hand (flag
`camera_hand_grip`, not `camera_use_hands`; no per-finger curls / hysteresis yet), published only, since G1+ has no
finger joints. 14(a): base velocity from hip displacement vs a calibrated neutral (no stepping detection, no leg
playback: the legs stay locked and the base glides), Gazebo set_pose in a zero-gravity world. Synthetic end-to-end
check 12/12 PASS in Gazebo; not yet tried with a real webcam. Stale input -> zero took 0.50 s in Gazebo (the plan's
0.2 s target is not met: bridge stale timeout + walk lost timeout; the pre-registered check allowed 0.6 s).
Later the same day (see docs/walk_hand.md):
- 14(a) gained a KINEMATIC leg stepping animation synced to the commanded velocity (`walk_leg_animation`; legs in the
  air, no balance).
- Hip sway / trunk lean now drive the waist (`camera_hip_sway`).
- Gazebo check 16/17: return-to-stand after stepping right was 0.036 rad vs 0.03 at 2.5 s.
- Full-body emulator (`camera_full_body`, KINEMATIC): legs retargeted from MediaPipe, base position from the hips,
  feet-on-floor height. Gazebo check 11/11 on run 3, after a leg-stop fix (freeze at the measured pose).
- Full-body v2 after live session 4: base from the feet (foot lock on the measured legs), pelvis yaw/roll on the base,
  waist = chest vs pelvis, jump height. Mock check 7/7; Gazebo check and live retry pending.

## What needs Gazebo / GPU later (not touched today)
- Gazebo Harmonic: stages 1–4 and 7–10, all sim validation, all latency numbers.
- Heavy GPU (one at a time): T2M inference (MoMask / T2M-GPT), LLM if not on CPU, Whisper ≥ `small` on
  GPU, open-vocabulary detection, RL training. On a 6 GB card these run **sequentially**: plan, then
  generate, then unload. They are never resident together alongside a rendering Gazebo.
- CPU-only, can be done any time: retargeting, safety filter logic, voice-edit ops, teach-mode storage,
  beat tracking, red-team prompt suite, hand-link protocol.

## Risks
| risk | why it bites | mitigation |
|---|---|---|
| **Balance** | A 35 kg biped with moving arms, waist lean (±0.52 rad) and fast T2M motions will fall without a whole-body controller. | Fixed-base first; safety caps waist lean and arm speed; CoM-over-support check in safety; RL balance (stage 11) as a separate flag. |
| **Retargeting accuracy** | Synthetic tests only so far. With 1 cm landmark noise: upper arm/forearm 4–5° median (≈9.5° p95), hand direction 10° / 22°, **palm normal 15° / 39°**. Real MediaPipe depth (z) error is larger than 1 cm, self-occlusion flips limbs, and there is no self-collision check in the retargeter. | Use MediaPipe Hands for the wrist when it matters; One Euro tuned live; visibility-gated hold; safety self-collision; measure on recorded webcam clips against a mocap-free check (e.g. a mirror-pose consistency test). |
| **6 GB GPU** | Gazebo rendering + T2M + LLM + Whisper don't fit together. | One heavy job at a time (rule 4); CPU Whisper/LLM fallbacks; 4-bit LLM; headless Gazebo for tests; precompute T2M clips. |
| **WSL2 webcam** | WSL2 has no webcam passthrough by default. | `usbipd-win` attach, **or** run MediaPipe on the Windows side and stream landmarks (JSON/UDP) into ROS. The retargeter only needs landmarks. |
| **Licences** | HumanML3D is derived from **AMASS** (research/non-commercial licence), and the SMPL body model is non-commercial too. T2M-GPT / MoMask weights trained on it inherit those terms in practice. | Research use only. Never commit data or weights (they live in git-ignored `models/`). Keep a "commercial-clean" path (teach mode + library clips + LLM edits) that works with T2M disabled. |
| **Kinematic surprises** | G1 zero pose has the elbow bent (segments 79° apart at q=0); "textbook" mappings are wrong. | IK on the real URDF chain; held-out FK-based tests (this already caught one wrong assumption). |
| **G1+ is new** | Few community assets target it. | 29-DoF fallback already supported by the retargeter (test covers it). |
| **LLM → unsafe motion** | Prompt injection via speech, ambiguous commands, hallucinated joints. | Planner emits only a JSON schema of known ops/clips; safety is independent of the LLM; red-team suite (stage 10). |

## Prior work to cite (verify exact bibliographic details before formal citation)
- **HumanPlus** (Fu, Zhao, Wu, Wetzstein, Finn; Stanford, CoRL 2024): RGB-camera real-time shadowing on
  Unitree H1 with a policy trained on AMASS, plus imitation learning from the shadowed data.
- **H2O / OmniH2O** (He et al., CMU, 2024): learned whole-body human-to-humanoid teleoperation from RGB / VR.
- **ExBody / ExBody2** (Cheng et al., 2024; Ji et al., 2024/25): expressive whole-body control; upper body
  tracks motion while legs keep balance.
- **PHC** (Luo et al., ICCV 2023): physics-based humanoid motion imitation.
- **Text-to-motion:** HumanML3D dataset + T2M (Guo et al., CVPR 2022), **T2M-GPT** (Zhang et al., CVPR 2023),
  **MoMask** (Guo et al., CVPR 2024), MDM (Tevet et al., ICLR 2023).
- **Language → humanoid motion:** Harmon (Jiang et al., CoRL 2024; T2M + VLM-based refinement on a humanoid),
  UH-1 (Mao et al., 2024; humanoid pose control learned from large human video).
- **Motion editing by text:** MotionFix (Athanasiou et al., SIGGRAPH Asia 2024).
- **Music → dance:** EDGE (Tseng et al., CVPR 2023).
- **LLM-robot red-teaming:** RoboPAIR, jailbreaking LLM-controlled robots (Robey et al., 2024).
- **Tools:** MediaPipe BlazePose GHUM 3D (Bazarevsky et al. 2020; Grishchenko et al. 2022),
  One Euro filter (Casiez et al., CHI 2012), legged_gym (Rudin et al., CoRL 2021).

### What makes this project different
Most of the work above is about *tracking* (copy the human, or generate a motion and track it). This
project is about the **interaction loop around motion**:
1. **Teach mode:** demonstrate a move, name it by voice, replay it by name. The user builds a personal
   motion library with no dataset licence attached.
2. **Voice editing:** "faster", "bigger", "only the left hand", "mirror it" are applied as *deterministic,
   testable ops* on clips. They are not regenerations. Harmon refines with a VLM; here the edit is
   explicit and reversible.
3. **Safety filter plus a committed red-team suite:** every source (camera, LLM, replay, dance) goes
   through one independent filter. Adversarial prompts and motion fuzzing are written before the fixes,
   and pass rates are reported honestly.
4. **Real prosthetic hand link:** the same finger-curl output drives a real 3D-printed hand. It is a
   physical end effector, not just a simulated one.
5. **Budget:** one person, a 6 GB GPU, everything local, CPU-first where possible.

## Today's limits (honest)
- Nothing ran in ROS, Gazebo or on a GPU. Package manifests were written but never built with `colcon`.
- Retargeting is verified on **synthetic** poses only (exact and with 1 cm Gaussian noise), not on real
  MediaPipe output, a webcam or a robot.
- The hand/palm convention for the G1+ rubber hand (palm = −Y left / +Y right of `wrist_yaw_link`) was
  inferred from the Dex3 thumb placement. It must be checked visually in RViz in stage 1.
- The timing test thresholds are host-dependent (this machine: ~1 ms typical frame, p95 15 ms on garbage
  input).
