# Hand grip + KINEMATIC walking MVP (2026-11-28)

Both are behind default-off flags in `config/features.yaml`: `camera_hand_grip` and `camera_walk_kinematic`.

## Hand open/close: `camera_hand_grip`
- **Input.** MediaPipe Hands landmarks, already sent by `body_cam.py` in pixel units, keyed by the subject's anatomical side.
- **Value.** `retarget/hand_grip.py` turns them into a grip per hand: 0 = open, 1 = fist. It is the mean over index, middle, ring and pinky of the summed MCP+PIP+DIP flexion, mapped 20°→0 and 240°→1. The thumb is ignored. Only angles are used, so the value is the same at any scale or orientation.
- **Filtering.** A low-pass with τ = 0.12 s. A side that isn't visible holds its last value; a side never seen is omitted.
- **Output.** `/humanoid/teleop/hand_grip`: `JointState` with `left_hand_grip` / `right_hand_grip`; velocity 1 means held.
- **The robot can't use it.** G1+ (`g1_pl`) has fixed rubber hands with **no finger joints**. `find_hand_joints` finds none and the teleop node logs that. The grip is published and moves nothing. The upstream `g1_29dof_with_hand` (Dex3-1) has 7 joints per hand; driving them would need a hand model in the xacro, a mapping, and the safety filter.

## Walking: `camera_walk_kinematic`, KINEMATIC MVP (no balance, no stepping legs)

**Why the sender adds an image anchor.** MediaPipe *world* landmarks are centred between the hips, so hip displacement is invisible in them. `body_cam.py` therefore sends an image-space anchor (HMN1 `FLAG_ANCHOR`, 16 B):
- the hip midpoint, in image-height units;
- the torso length;
- the lowest visibility among the hips and shoulders.

**Pipeline:**
1. `walk_node` (`humanoid_teleop.walk`) calibrates a neutral pose: 1.5 s standing still, and moving restarts the calibration.
2. It turns displacement into a walking *intent*: the fraction of max speed per axis, in [−1, 1].
   - **Lateral:** hip x in torso lengths. Stepping to *your* left = image right, so the robot goes to *its* left.
   - **Forward:** relative torso size; closer = forward.
   - **Yaw:** the world-landmark hip line.
3. The intent passes through deadband → linear to full scale (saturated) → low-pass (τ = 0.25 s). Tuning is in `src/humanoid_teleop/config/walk.yaml`.
4. `safety_node` is the only publisher of `/humanoid/base/cmd_vel`. It scales by `walk.max_speed` in `safety.yaml` (0.3 m/s, 0.2 m/s, 0.5 rad/s) and clamps. The command is zero when:
   - the request is stale (> 0.3 s), non-finite, or the mode is not `camera`;
   - stop arrives: the zero is published inside `_apply_stop`, before anything else.
5. `kinematic_base_node` (`humanoid_control.kinematic_base`) integrates the command, with zero after 0.3 s without a command. It publishes TF `walk_odom → pelvis` and `/humanoid/base/pose`, and calls `/world/kinematic_walk/set_pose` at 30 Hz.

**Robot setup.** `sim.launch.py kinematic_walk:=true` gives:
- no world weld (`fixed_base:=false`), legs locked;
- the zero-gravity world `humanoid_bringup/worlds/kinematic_walk.sdf`, robot spawned with the pelvis at 0.81 m.

The robot *glides*: no leg motion, no contacts that matter.

**Safety behaviour:**
- **Lost pose:** no pose, no anchor, low visibility, or a mirrored frame → zero in that frame; the filter restarts from zero.
- **Stop:** the walk node also latches stop until the mode returns to `camera`.

## Checks
- **Host held-out tests** (committed before the code, 65e7a04; two test fixes in their own commits a4be9de and f0685ba): `test_hand_grip.py`, `test_walk_intent.py`, `test_base_gate.py`, `test_kinematic_base.py`.
- **One command:** `DEADLINE=22:30 scripts/walk_hand_check.sh gazebo` or `scripts/walk_hand_check.sh mock`.
  - It feeds a synthetic HMN1 stream through the real bridge and judges against `docs/walk_hand_thresholds.yaml` (pre-registered).
  - Gazebo runs take the shared lock `~/projects/.gpu_lock` (`scripts/gpu_lock.sh`).
- **Results 2026-11-28** (`docs/results/data/walk1/`):

| check | mock | Gazebo (RTF 0.78) |
|---|---|---|
| calibrated, neutral drift | PASS, 0.00 m | PASS, 0.00 m |
| step left (need ≥ 0.30 m in 3 s) | 0.55 m, dx 0.00 | 0.44 m, dx 0.00 |
| step forward (need ≥ 0.45 m) | 0.82 m, dy 0.00 | 0.77 m, dy 0.00 |
| stop → cmd zero (≤ 0.1 s) | 0.002 s | 0.002 s |
| stop → model still 0.3–1.3 s later (< 1 cm) | 0.00 (base) | 0.00 (Gazebo) |
| grip: left fist > 0.8, right open < 0.2 | 1.00 / 0.00 | 1.00 / 0.00 |
| grip held 2 s with hands gone (< 0.05) | 0.00 | 0.00 |
| sender dies → cmd zero (≤ 0.6 s) | 0.30 s | 0.50 s |
| Gazebo model vs base pose (median < 2 cm) | n/a | 1e-7 m (p95 7.6 mm, 102 samples) |

**Not tested:**
- a real webcam (`scripts/live_walk_session.sh` + `scripts/live_walk_capture.py`);
- yaw and turning end to end (unit tests only);
- RViz with `walk_odom`;
- `set_pose` on a world-welded model (not tried; the MVP avoids the weld);
- mirrored senders (dropped as lost, by design).

**Measured gaps:**
- Stale input → zero took 0.50 s in Gazebo, above plan stage 14's 0.2 s target. The pre-registered check allowed 0.6 s.
- The distances are wall-clock based, so RTF 0.78 shortens them.

## Leg stepping animation + hip sway (2026-11-28 evening): KINEMATIC, behind default-off flags

**Leg stepping animation, `walk_leg_animation`.** The legs swing in the air in time with the safety-gated `/humanoid/base/cmd_vel`. Nothing balances or carries weight: the base is still set kinematically.

- **Pipeline:** `gait_node` (`humanoid_control.gait`) → `/humanoid/legs/target` → safety-node `LegGate` → `leg_trajectory_controller`.
  - The gate clamps to the URDF limits, caps speed per joint group (from `safety.yaml` `legs`), holds on stale input, and holds when stopped or not in camera mode.
  - The safety node is the only publisher to the leg controller.
- **Legs in ros2_control:** `sim.launch.py kinematic_walk:=true leg_animation:=true` sets xacro `lock_legs:=false leg_control:=true`. The 12 leg joints come from `scripts/gen_description.py`.
- **Gait parameters:**
  - Step frequency is 0.9–1.4 Hz and rises with speed. Stride = v/(2f), capped at 12 cm.
  - The swing foot travels with the commanded direction and the stance foot against it. The direction is checked with URDF FK, with no mirror swap.
  - Foot lift is 1.5 cm, with knee ∝ sin²ψ so there is no kink at lift-off.
  - Turning uses hip yaw.
  - At zero speed the legs return to the stand pose (all 0).

**Hip sway, `camera_hip_sway`.** The operator's hip-line yaw and roll, and the trunk lean, drive `waist_yaw/roll/pitch` (`retarget/sway.py`).
- **Pipeline:**
  - A neutral is calibrated while standing still.
  - The waist values pass through a 0.03 rad deadband, then a low-pass with τ = 0.15 s.
  - When the pose is lost the waist holds. The safety node clamps it with `safety.yaml` waist overrides: yaw ±0.8, roll ±0.35, pitch −0.3…0.5.
- **Arms:** they are retargeted through the *swayed* robot torso, with the pelvis frame fixed at the operator's neutral (`retarget(..., waist=, pelvis=)`).
  - Without that, a whole-body roll sent the right forearm into the torso, and the stream gate held the whole command. That was found by the mock check, with its held-out test committed first.

**Check:** `scripts/legs_sway_check.sh gazebo|mock`, thresholds in `docs/legs_sway_thresholds.yaml`. Results in `docs/results/data/legs1/`:

| check | mock | Gazebo |
|---|---|---|
| stand (legs within 0.03 rad) | 0.000 | 0.000 |
| step left / right: hip roll range, lifts, swing-foot velocity | 0.11 rad, 5, +0.28 / −0.29 m/s | 0.095 rad, 3, +0.22 / −0.21 m/s |
| step forward / back: hip pitch range, lifts, swing-foot velocity | 0.29 rad, 5, +0.43 / −0.42 m/s | 0.23 rad, 3, +0.27 / −0.31 m/s |
| back to stand 2.5 s after each step (< 0.03 rad) | all ~0 | left 0.0003, **right 0.036 FAIL**, fwd 0.001, back 0.018 |
| stop mid-step: leg speed < 0.05 rad/s | 1e-7 | 0.031 |
| sway: turn left / lean forward / left hip up | 0.36 / 0.27 / 0.036 m | 0.36 / 0.27 / 0.036 m |
| waist holds on pose loss (< 0.02 rad) | 2e-7 | 7e-5 |
| total | 17/17 | **16/17** |

The Gazebo FAIL was not re-run and the threshold is unchanged. Hypothesis, not verified: the filters decay on sim time while the check waits wall time, and the leg controller adds lag. RTF was not recorded in this run.

**Not tested:**
- a real webcam;
- leg motion while turning, in Gazebo (unit test only);
- sway combined with walking turns: the hip yaw also drives the walk's yaw rate.

## Full-body emulator `camera_full_body` (2026-11-28 night): KINEMATIC, clearly not balancing

The robot copies the operator's whole pose. The base is set directly and nothing balances.

**Legs** (`retarget/legs.py`):
- **Directions:** the operator's thigh, shank and heel→toe come from MediaPipe 23–32 (23/25/27/29/31 = subject's LEFT → robot LEFT).
- **Frame:** they are expressed in the operator's *neutral* pelvis frame, the same frame the arms use with sway.
- **Solver:** a closed-form start, then Gauss–Newton on the G1+ URDF FK (hip pitch/roll/yaw, knee, ankle pitch). Ankle roll = 0: one foot vector can't show it.
- **Filtering:** neutral calibration (standing = stand pose), then a low-pass with τ = 0.12 s.
- **Holding:** a leg whose landmarks are under 0.5 visibility holds alone; with no pose, everything holds.
- **Output:** `/humanoid/legs/target` → safety `LegGate`. The gate clamps to the URDF limits tightened by `safety.yaml` `legs.joint_limit_overrides` and caps speed per group. On stop it **freezes at the measured pose**.

**Waist:** `retarget/sway.py`, the same as `camera_hip_sway` (pelvis twist/tilt + trunk lean).

**Base position** (`body_follow.py`):
- **Model:** a pinhole model on the image anchor (`torso_m` 0.5 m, `vfov_deg` 43) turns hip displacement into metres. That target is driven by the existing walk-intent → base-gate path (max speeds from `safety.yaml`).
- **Yaw:** yaw rate 0; turning shows through the hips and waist.
- **Height:** `kinematic_base.ground_height` keeps the lower ankle on the floor, so squatting lowers the robot and a raised knee keeps the other foot down.

**Launch:** `sim.launch.py kinematic_walk:=true full_body:=true`.

**Follow camera:** in a live session the Gazebo GUI camera follows the robot from a 3/4 front-left view (`scripts/gz_follow_cam.sh`, offset 2.5, 2.5, 1.3 m). It is untested headless.

**Check:** `scripts/full_body_check.sh gazebo` (synthetic operator legs from the robot's own FK). Thresholds are in `docs/full_body_thresholds.yaml`; results in `docs/results/data/fullbody1/gazebo/`.

| run | result |
|---|---|
| 1 | 10/11: `stop_legs_hold` 0.25 rad/s after stop (limit 0.05) |
| 2 (+ post-stop series recorded) | 10/11: the knee kept moving 0.32 → 0.72 rad for ~1 s. The gate held its last *command*; the measured leg lagged 0.4 rad |
| 3, after `LegGate.freeze(measured)` (test committed first) | **11/11** |

**Run 3 values:**
- **Knee lift:** left knee 1.50 rad, 0.28 m above the right; right leg 1e-9.
- **Right leg out:** right ankle −0.23 m.
- **Squat:** knees 1.80; the Gazebo model dropped 0.25 m.
- **Steps:** base at 0.24 m for a 0.3 m lateral step, 0.36 m for a 0.4 m closer step (tolerance 0.10).
- **Left leg invisible:** it holds within 2e-7 while the right knee changes 1.2 rad.
- **Stop:** 0.005 rad/s.
- **Pose loss:** holds within 1e-7.

**Measured limits:**
- Legs track in Gazebo with roughly 0.2 s time constants (visible in the run-2 series).
- The base steps fall 4–6 cm short (3 cm deadband plus the P approach).

**Not tested:**
- a real webcam, so the real MediaPipe leg accuracy is unknown;
- the pinhole numbers assume a 0.5 m torso and a 43° vertical FOV;
- the follow camera.

## Full-body emulator v2 (2026-11-28 late): base from the FEET, pelvis orientation, jump. Still KINEMATIC

Live session 4 feedback:
1. Shaking the hips made the robot walk, because the base followed the hip centre.
2. The hips didn't bend or twist like the operator's: the pelvis was kept upright and absolute hip angles went to the waist.
3. Jumps weren't copied.

**Changes in v2:**
- **Base xy from the feet (`humanoid_common.foot_lock`), run in the safety node on the MEASURED legs.**
  - A foot that is down stays locked at its world spot.
  - A foot is lifted when its ankle is ≥ 3 cm above the other one. When it comes down it is re-locked where it landed, counting as a step if it moved more than 5 cm.
  - The pelvis xy follows from the locked feet through the FK, so hips over planted feet don't travel.
- **Pelvis orientation from the operator.** Yaw and roll come from the hip line *with* its tilt (`retarget/pelvis.py`), relative to the neutral. They are low-passed like the legs and set on the base. Pitch isn't observable from the hips, so it is 0.
- **Waist = chest relative to pelvis** (Retargeter `use_torso` with `pelvis=`): shoulder-line vs hip-line twist, lateral bend, lean. Legs are retargeted in the same tilted pelvis frame.
- **Height.**
  - The lower ankle stays on the floor, so a squat lowers the base.
  - Flight = image pelvis rise (One-Euro: `min_cutoff` 0.6 Hz, `beta` 12) not explained by the legs, beyond a 3 cm deadband. A jump raises the base.
- **Safety: `BasePoseGate`** (`safety.yaml` `full_body`):
  - speed caps: 0.8 m/s xy, 2.0 m/s z, 2 rad/s angular;
  - ranges: roll ±0.35, yaw ±1.0 rad, z −0.40…+0.35 m;
  - stale input holds, stop freezes.
  - The safety node is the only publisher of `/humanoid/base/pose_cmd`. The kinematic base sets it (`pose_mode`).
- **Recorder:** `scripts/live_record.py` runs through every live session (`record.jsonl`). `scripts/waist_compare.py` reports the operator vs robot waist per axis: ranges, gain, rms, lag, and time at the limit.

**Numbers asked for in (2):** the operator vs robot waist numbers from session 4 do not exist; nothing recorded them. The next session records them automatically.

**Robot leg reach:** the G1+ leg is 0.606 m from hip roll to ankle. Steps are direction-matched, so a human step comes out as a shorter robot step.

**Checks** (`scripts/full_body_check.sh mock|gazebo`, thresholds in `docs/full_body2_thresholds.yaml`, results in `docs/results/data/fullbody2/`):

| run (mock) | result |
|---|---|
| 1 | crashed in the synthetic-leg helper IK (fixed in its own commit). Hip shake: net 5e-9 m, foot drift 4.7 cm FAIL |
| 2 (pelvis yaw/roll filtered like the legs) | 6/7: foot drift 3.4 cm FAIL; step +0.16 m; jump +0.17 m; twist waist yaw 0.40; pelvis roll on base 0.15 |
| 3 (foot lock on the measured legs in the safety node; test first) | **7/7**: net 7e-9 m, foot drift 1.5 cm, step +0.15 m (for 0.2 m), jump +0.17 m, twist 0.40, pelvis roll 0.15 |

**Gazebo:** not run yet. The lock is reserved for the overnight Gurdy 3.0 run.

**Not tested:**
- a real webcam;
- ankle roll (0);
- pelvis pitch (0);
- Gazebo leg lag with v2: the base now follows the measured legs, so it should not make the feet slide, but this is unverified.

## Teach mode for the full-body emulator (2026-11-28 night, CPU only)

**Commands:**
- "record a move called <name>" … "done";
- "play <name>";
- "list moves";
- "rename <a> to <b>";
- "delete <name>".

**What a clip holds:** the 19 upper-body joints (waist included), the 12 legs and 5 base channels: `base_x`/`base_y` relative to the clip start, `base_z`, `base_roll`, `base_yaw`.

**On save** (`humanoid_brain/motion/teach.py`, `humanoid_safety/full_body_clip.py`):
1. Still frames at the start and end are trimmed.
2. The clip is smoothed (zero-phase, 0.1 s).
3. `check_full_body` checks it:
   - upper body: limits, speed and self-collision;
   - legs: `safety.yaml` limits and speed caps;
   - base: ranges and speed caps.
4. If **only speed caps** are broken, the clip is slowed (times × 1.15 per step) until it fits, and the reply says "slowed to N %".
5. Limit or collision violations refuse the save: "I won't save '<name>': … Nothing was saved."

**Playback:**
- The brain sends the full trajectory to `/humanoid/cmd/brain`.
- The safety node splits it and **re-checks** it.
- It plays the upper body through the trajectory filter and controller, and streams legs and base through the LegGate and BasePoseGate (relative to the base position at the start).
- Stop cancels playback.
- In teach mode, legs and base follow the operator, as in camera mode.

**Mock check** `scripts/teach_check.sh mock` (thresholds `docs/teach_thresholds.yaml`, results `docs/results/data/teach1/`):

| run | result |
|---|---|
| 1 | step refused (speed cap) and probe crash: see INC records |
| 2 | **7/8** |

Run 2 details:
- **Pass:**
  - record;
  - list;
  - play (left knee 1.18 rad, base +0.17 m);
  - rename;
  - unsafe refused;
  - delete.
- **FAIL `saved`:** the clip is 2.8 s against the pre-registered 1.6–2.6 s. The cause is not established; leg filter tails may stretch the trim.
- **`stop_during_play` passed vacuously:** the replay was rejected ("mode idle (stopped)") before it started. Not investigated.
- **Wrong refusal reason:** the unsafe "deep kick" (knee 2.6) was refused citing *left hip yaw −1.69 rad*. At hip flexion beyond 90° the leg retargeter's yaw is unreliable.

**Gazebo:** not run; it is tomorrow's step (`scripts/teach_check.sh gazebo`).

**Live (tomorrow):** `FULL=1 TEACH=1 scripts/live_walk_session.sh`, then `scripts/say.sh "record a move called kick"`, demonstrate, `scripts/say.sh "done"`, and so on.

**Teach fixes (2026-11-28, 22:00–22:10, mock):**
- **Stop check made real.** It now FAILS unless the legs are moving (> 0.3 rad/s) when stop is sent.
  - The earlier "mode idle (stopped)" rejection was timing: the brain needs ~0.75 s from the text to publishing the trajectory, the probe stopped after a fixed 0.8 s, and the stop arrived first.
  - Runs 3 and 4: moving when stopped; legs at ~2e-8 rad/s afterwards. Reply: "I started playing 'big kick' but had to stop: stopped."
- **Deep hip flexion.**
  - Cause: the foot term of the hip-yaw estimate ignored the sign of cos(knee + ankle), so yaw flipped by π with the knee folded.
  - Fix: sign from cos(knee), weight → 0 near knee 90°, and a fallback if Gauss–Newton leaves the physical branch.
  - Result: the deep kick is now refused for "left knee reaches 2.37 rad, above its limit 2.30".
- **Clip 2.7 s (FAIL against 1.6–2.6 s).** Cause confirmed: the leg low-pass tail keeps the trailing knee above 0.05 rad/s for ~0.44 s (diagnostics: last moving `right_knee_joint` 0.057 rad/s). Not fixed yet.

**Mock teach check after the fixes: 7/8**, the only FAIL being `saved` (2.7 s). Brain text→trajectory latency is ~0.75 s in the container; not profiled.

**INC-0035 attempts (2026-11-28, 22:15–22:35, mock; `saved` still FAIL, threshold unchanged):**

| run | change | clip | last moving at the end |
|---|---|---|---|
| 5 | stillness relative to the channel's peak | — (host test only) | — |
| 6 | trim on the leg signal with the 0.12 s low-pass inverted (x + τ dx/dt) | 2.9 s | `right_knee_joint` |
| 7 | teach records the RAW leg angles (`/humanoid/legs/raw`), no inversion | 5.3 s, slowed to 50 % (≈2.65 s unslowed) | `base_y` 0.035 m/s |

- **Run 5:** the relative stillness test cannot meet 0.15 s, because the settle starts at the peak speed.
- **Run 6:** the exact inverse works on the host test, but on ROS data it stays "moving". My unverified hypothesis is timestamp jitter amplified by the derivative.
- **Run 7:**
  - The raw legs exceed a speed cap, so save slows the clip.
  - The end tail is now the base, which follows the robot's measured legs. That the measured-leg lag causes it is a hypothesis.
  - Kept: raw recording is the faithful copy, and the slowed playback is honest.

**Open questions:** whether the base should also be recorded from the operator side, and whether the synthetic demo step (0.5 s per foot) is faster than the leg caps allow.

## Voice intents (mock LLM): one grammar for all modes

- **`tools.intent_schema()`:** a `oneOf` over every tool with its own argument schema, plus a clarifying reply. It is the JSON grammar for constrained decoding (Ollama `format`); `validate_call` still checks every call.
- **New `walk_mode` {on}:**
  - flags: needs `camera_walk_kinematic` or `camera_full_body`;
  - router phrases: "walk mode on/off", "enable/disable walking", "walking on/off";
  - ROS: the brain publishes `/humanoid/walk/enable_request`, and the safety node answers on the latched `/humanoid/walk/enabled`. With walking off, the base velocity is blocked, and in full body the base xy holds while height and orientation still follow.
  - The reply comes only after confirmation.
- **Tests** (`test_voice_intents.py`, 21 tests):
  - copy me, record / play / list / rename / delete, wave / dance, walk on / off through the FakeLLM;
  - stop never reaches the LLM (5 phrasings);
  - bad plans execute nothing: no JSON, unknown tool, bad enum or type, > 4 calls;
  - LLM down falls back to the router.
- **Not tested:** walk on/off in a running ROS stack, and a real Ollama model (tomorrow under the lock).
