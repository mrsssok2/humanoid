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
