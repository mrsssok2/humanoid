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
