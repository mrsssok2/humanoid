# RL phase 2: a physics-based G1+ policy (gravity ON) that balances and tracks retargeted human motion

Flag: `rl_balance_policy` (default **off**, `config/features.yaml`). Status 2026-11-29: **prep only**. Nothing has been
trained, and no GPU was used for this prep.

**Goal:** replace the kinematic base (today `kinematic_base_node` sets the pelvis pose directly in a zero-gravity world)
with a policy that keeps G1+ upright under gravity. It must walk forward, backward and sideways, turn, show hip sway
and do small hops, following the operator's retargeted motion.

## 0. Decisions (user, 2026-11-29)
1. **Speed caps stay as they are.** Clips are **slowed** until every joint is under 90 % of its `safety.yaml` cap
   (`retarget_clip.min_time_scale`). For CMU 08_01 that is ×2.81, and the walk then runs at 0.49 m/s, inside the
   envelope.
2. **Phase 2 runs live in MuJoCo** (no sim-to-sim gap). Gazebo stays for the kinematic demo.
3. **Cloud budget: about $10 in total.** Stage 1 is **minimal**: Playground's stock G1, stand + walk inside our envelope
   (|vx| ≤ 0.5, |vy| ≤ 0.3, |wz| ≤ 0.8). The first step is a 15-min Colab smoke run to **measure** steps/s
   (`scripts/rl_estimate.py`). A paid run happens only after the measured estimate fits the budget; the RunPod script
   refuses a full run without it.

## 1. What exists now (built and host-tested on CPU)

| Piece | File | Tested how |
|---|---|---|
| G1+ MJCF (31 DoF, floating base, gravity on, limits = `safety.yaml`) | `scripts/gen_mjcf.py` → `src/humanoid_description/mjcf/g1_plus.xml` (generated; never hand-edit) | `test_rl_skeleton.py`: in sync with the generator; loads; 31 actuators; every joint range and actuator ctrlrange = the safety-tightened limits; unactuated robot falls |
| CPU env skeleton (obs, action, rewards, falls) | `src/humanoid_rl/humanoid_rl/env.py` | random-policy rollout runs (about 1,540 control steps/s on one laptop CPU core); targets clipped to limits |
| BVH reader + mocap → G1+ clip with **our** retargeting code | `mocap/bvh.py`, `mocap/retarget_clip.py` | synthetic BVH (FK known answer); synthetic standing skeleton → straight legs; **one real CMU clip (08_01 walk) run locally, results in §5** |
| Numpy-free policy runtime | `runtime/mlp.py` | equals a numpy reference; imports no numpy, torch or jax |
| Export: Brax params → JSON (runtime) and ONNX | `export.py` | JSON runtime and onnxruntime agree to 1e-4 on synthetic Brax-shaped params |
| Held-out evaluator | `scripts/rl_eval.py` | baseline "hold the stand pose": **falls 20/20** (no balance; expected). Limits and speed checks run |
| Stage-1 training, resumable | `scripts/rl_train_stage1.py`, `notebooks/rl_phase2_colab.ipynb`, `scripts/runpod_train.sh`, `requirements-train.txt` | resume bookkeeping unit-checked only. **Not run on a GPU** |
| Pre-registered thresholds + held-out eval set | `docs/rl_phase2_thresholds.yaml`, `src/humanoid_rl/eval/eval_commands.yaml` | committed before any env code or training (61ed54d) |

## 2. Framework: MuJoCo Playground, two versions (found during prep)

- **Playground ≤ 0.2.0 = MJX/JAX + Brax PPO.** It contains the G1 locomotion example (`G1JoystickFlatTerrain`, velocity
  tracking, 29-DoF menagerie G1, tuned config: 200M steps, 8192 envs, policy MLP 512-256-128). **Stage 1 uses this,
  pinned at `playground==0.2.0`, `brax==0.14.2`.**
- **Playground 1.1.0 (current) moved to MuJoCo Warp + PyTorch (rsl_rl).** The G1 joystick env is gone; it now has
  `G1WholeBodyTracking` (BeyondMimic-style motion tracking). **Stage 2 (motion imitation) starts from this.**
- **Risk:** two stacks (JAX for stage 1, PyTorch for stage 2), so two training paths. Both export the same plain MLP
  to ONNX / JSON, so deployment is shared. Alternative: write the velocity task on 1.1.0 too and use one stack.
  Decide after the stage-1 smoke run.

## 3. Model: G1+ URDF → MJCF

- Built with MuJoCo's own URDF importer from the **unmodified** upstream `g1_pl.urdf` (Unitree, BSD-3).
- Generator changes:
  - freejoint on the pelvis;
  - floor and gravity −9.81, timestep 2 ms;
  - one position actuator per joint (kp/kv per group in `mjcf.py`, starting values to tune);
  - force range = URDF effort;
  - `stand` keyframe.
- **Limits = `safety.yaml`.** Joint ranges and ctrlranges are the URDF limits tightened by
  `joint_limit_overrides` + `legs.joint_limit_overrides` (the safety node's own file). The policy learns inside the
  envelope the safety node enforces. Exact values are written (MuJoCo's XML writer rounds to about 6 digits; the
  generator puts the exact numbers back).
- **Contacts:**
  - the URDF's foot spheres collide with the floor;
  - every other collision mesh collides with the floor only, to detect falls;
  - no mesh–mesh self-collision (MJX cost). Self-collision of *targets* is still checked by the safety filter's
    capsules at run time.
- **Stage 1b (not built): a Playground-compatible G1+ variant.** Playground's G1 env expects:
  - named geoms `left_foot`/`right_foot`, shins, thighs and `*_hand_collision`;
  - sites `left_foot`/`right_foot`/`*_palm`;
  - sensors `gyro`, `upvector`, `local_linvel`, `global_linvel`, `global_angvel`, `accelerometer`;
  - keyframe `knees_bent`;
  - 29 joints, while G1+ has 31 (+ `neck_yaw`, `neck_pitch`).

  Plan: generate this variant from the same generator (primitive foot boxes instead of spheres, the sensors and sites),
  then subclass `Joystick` with the G1+ XML. The neck joints are held at 0 by PD and excluded from the action, or kept
  as 2 extra actions.

## 4. Observation, action, rewards (stage 1; CPU reference = `env.py`)

- **obs (104):**
  - base angular velocity (body frame);
  - projected gravity;
  - command (vx, vy, wz);
  - joint position − stand pose (31);
  - joint velocity (31);
  - last action (31);
  - gait phase sin/cos.

  The critic additionally gets privileged state (Playground's `privileged_state`: true base velocity, contacts,
  friction, pushes).
- **action (31):** joint position target = stand pose + 0.25·a (Playground uses 0.5), clipped to the safety limits.
  PD runs in the sim at 500 Hz; the policy runs at 50 Hz.
- **Rewards, stage 1 (velocity tracking):**
  - Kept from Playground's tuned G1 set: `tracking_lin_vel` 1.0, `tracking_ang_vel` 0.75, `feet_air_time` 2.0,
    `feet_phase` 1.0, `orientation` −2.0, `ang_vel_xy` −0.15, `feet_slip` −0.25, `stand_still` −1.0,
    `termination` −100, `dof_pos_limits` −1.0, `pose` −0.1, `joint_deviation_hip/knee`.
  - **Added: a speed-cap penalty**, hinge loss on |Δtarget|/dt above the `safety.yaml` caps (§7).
  - Command envelope = the eval envelope: |vx| ≤ 0.5, |vy| ≤ 0.3, |wz| ≤ 0.8. Hip sway and small hops come in stage 2.
- **Rewards, stage 2 (motion imitation, BeyondMimic-style in Playground 1.1):**
  - tracking of joint positions and velocities, key-body positions and orientations, and root velocity of the
    reference clip;
  - plus the stage-1 regularisers and the speed-cap penalty.
  - **Live use needs a causal variant.** BeyondMimic sees future reference frames; our live reference only has the
    present (plus the walk intent). We train with 0 and with a few frames of lookahead, then measure the difference
    on held-out clips.

## 5. Motion data: public mocap only (no self-recorded clips)

| Source | Licence (as checked 2026-11-29) | Commercial use | Redistribute raw | Share derived (retargeted clips, trained weights) | What we commit |
|---|---|---|---|---|---|
| **CMU Graphics Lab Motion Capture Database**, BVH via the cgspeed conversion (GitHub mirror `una-dinosauria/cmu-mocap`) | "free for use in research and commercial projects worldwide"; acknowledgement requested: "The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217." cgspeed: "no additional restrictions". **Caveat:** quoted from the 2010 README in the mirror. The live mocap.cs.cmu.edu page failed to load (TLS error) and was **not verified**. Check it in a browser before any commercial use. | yes (per the quote) | not stated explicitly | not restricted (per the quote) | **nothing** (data stays in `data/mocap/`, git-ignored). Retargeted CMU clips / weights *could* be committed after the live terms are verified; until then they are not. |
| **Ubisoft LAFAN1** (`ubisoft/ubisoft-laforge-animation-dataset`, `lafan1.zip`, BVH, 77 sequences, about 4.6 h, 30 fps) | **CC BY-NC-ND 4.0** (repo `license.txt`, verified) | **no** | non-commercial only, with attribution | **no**: "You do not have permission under this Public License to Share Adapted Material." Retargeted clips and policies trained on them are kept **local only** | **nothing**, ever: no data, no retargeted clips, no weights trained on it |
| AMASS / HumanML3D (and models trained on them) | research / non-commercial (CLAUDE.md rule 7) | no | no | no | not used |
| Unitree G1 description | BSD-3 | yes | yes (keep LICENSE) | yes | URDF (already), generated MJCF |

- **Enforcement:**
  - `data/`, `rl_runs/` and `*.onnx` are git-ignored;
  - `test_no_mocap_data_committed` fails if any `.bvh/.c3d/.fbx/.amc/.asf/.npz` or LAFAN1 data file is tracked;
  - `scripts/fetch_mocap.sh lafan1` refuses to run without `--accept-cc-by-nc-nd`;
  - policies trained with any LAFAN1 clip are marked `nc_nd: true` in their export metadata and never pushed.
- **Not used:** the Hugging Face "LAFAN1 Retargeting Dataset for G1" that Playground 1.1's docs point to is a shared
  adaptation of LAFAN1, which LAFAN1's own licence doesn't permit. We retarget LAFAN1 ourselves, locally.
- **Held-out split (pre-registered):** CMU subjects 35 and 16; LAFAN1 subject5 (the dataset's own test split).
- **First real clip, CMU 08_01 "walk" (2.3 s), measured on CPU:**
  - The cgspeed **frame 0 is an added T-pose**. Keeping it gives a fake 44.5 rad/s shoulder jump, so
    `MocapConfig(drop_first_frame=True)` is set for CMU.
  - Without it, natural walking peaks at **10.0 rad/s at the knee (`safety.yaml` leg cap 6) and 10.1 rad/s shoulder
    yaw (arm cap 4)**.
  - At G1 scale the base moves 3.16 m in 2.3 s (**1.37 m/s**, nearly 3× our 0.5 m/s envelope). Clips will be slowed
    (`time_scale` about 2) or filtered, never trained above the caps.
  - Right hip roll and right ankle pitch sit at their safety limits in more than 5 % of frames. Retargeting quality on
    real clips needs a look (the straight hanging arm comes out about 11° short of straight).

## 6. Domain randomisation (training ranges; eval uses narrower ones, pre-registered)

| Item | Range |
|---|---|
| Floor friction | 0.4–1.25 |
| Link masses | ±10 %, torso +0–3 kg |
| CoM offset | ±2 cm |
| kp/kd | ±10 % |
| Joint zero offsets | ±0.02 rad |
| Armature | ±20 % |
| Action latency | 0–2 steps |
| Observation noise | Playground's G1 scales |
| Pushes | every 5–10 s, up to 1.0 m/s |
| Terrain | flat first, rough terrain after the flat policy passes |

## 7. How the safety node still gates it

- The policy is a new motion source like any other (CLAUDE.md rule 6). Its 50 Hz joint targets go to the safety node,
  never straight to controllers. The safety node stays the only publisher to the controllers.
- **Limits:** trained inside the same `safety.yaml` limits, so the clamp should be a no-op. The evaluator counts every
  frame where it would act (`targets_in_limits` must be 0).
- **Speed caps:** trained with a hinge penalty at the caps, and evaluated (`speed_caps` must be 0 frames).
- **Decided (§0): keep the caps** (hip 5, knee 6, ankle 6 rad/s; arms 4). Train slower gaits and slow every clip
  under the caps. Risk: a dynamic walk at 0.5 m/s may need faster knees than 6 rad/s. If the speed-cap check fails at the
  envelope's edge, the envelope shrinks; the caps don't grow.
- **Clamping a balancing policy's actions changes the dynamics it learned.** If the gate clamps often, the policy can
  fall. The eval treats any clamp frame as a failure.
- **Stop:** a balancing robot must not freeze limp or rigid mid-step. `stop` = zero velocity command + stand
  behaviour from the same policy (trained with zero commands and `stand_still`). Freezing at the measured pose stays
  the fallback when the policy is not running or the robot has fallen. `stop` still never goes through an LLM.
  Pre-registered: settle < 1 s from 0.5 m/s with 0 falls.
- **The base:** with physics on, nothing sets the pelvis pose. `kinematic_base_node`, `base_pose_gate` and the foot lock
  stay for the kinematic mode (flag off → unchanged behaviour). With `rl_balance_policy` on, the walk intent / retargeted
  reference becomes the policy's command, and the base gate limits the commanded velocities.

## 8. Simulator for deployment (decision)

The policy trains in MuJoCo, but the live demo runs in Gazebo with ros2_control PD controllers. A MuJoCo → Gazebo
transfer is a real sim-to-sim gap (contacts, PD implementation, timestep). Options: (a) run MuJoCo as the live simulator
for phase 2 (simplest, no gap); (b) match Gazebo's PD and contacts and measure the transfer with the same eval.
**Decided (§0): (a).** Phase 2 runs live in MuJoCo; Gazebo stays for the kinematic demo (flag off).

## 9. Runtime and export

- Training exports the actor MLP to ONNX (`policy.onnx`) and to JSON (`policy.json`).
- The robot-side runtime is `runtime/mlp.py`, pure CPython: no numpy, torch or jax. It is about 60k multiply-adds per
  step for 104-256-128-31; it must be measured at 50 Hz on the target.
- I did **not** look at Gurdy 4.0's runtime (CLAUDE.md rule 1: work only inside this project). This one is written from
  the same idea (dependency-free inference from exported weights).
- The ONNX file is for tools and other runtimes; ONNX → JSON is provided.

## 10. Stages, budget and GPU hours (measure first)

| Stage | What | Where | Cost |
|---|---|---|---|
| 0 | **Smoke run, minimal stage 1** (stock G1, our envelope, 5M steps, 4 evals): measures steps/s | Colab free GPU | $0, ~15 min |
| 1a | Stock G1 full run, our envelope (200M steps; maybe fewer for the small envelope) | the cheapest GPU whose *measured* estimate fits | **from the measurement** (`rl_estimate.py`); must fit the ~$10 |
| 1b | G1+ port (Playground-compatible variant), velocity tracking | same | only if 1a leaves budget; else after a budget decision |
| 2 | Motion imitation (tracking), CMU slowed under the caps (+ LAFAN1 locally) | — | **does not fit ~$10** (earlier estimate 30–80 GPU-h); needs a new budget decision |

My earlier figure of "45–110 GPU-h" was an **unmeasured estimate** and is replaced by the measurement. The
measured smoke-run numbers (GPU type, steps/s, compile time, GPU-h for 200M steps) go here before any paid run.
A Colab T4 rate does not carry over to a rented A100/4090: measure on the GPU you will pay for (another 15-min smoke run).

## 11. Risks

1. **Two framework stacks** (MJX/Brax vs Warp/PyTorch), §2.
2. **Speed caps vs dynamic walking** (§5 numbers; §7 decision).
3. **The causal tracking gap** (no future reference live), §4.
4. **MuJoCo → Gazebo transfer**, §8.
5. **Licences:** CMU live terms not verified; LAFAN1 non-commercial and no derivatives (§5). Any public demo of a
   LAFAN1-trained policy is a *share of adapted material* question. Keep LAFAN1 policies local or train public ones
   on CMU only.
6. **Retargeting quality on real mocap:** our retargeter was built for MediaPipe, and the BVH → landmark mapping
   is new (§5 findings).
7. **The shared 6 GB laptop GPU** is never used for training (rule 4). Training is Colab/RunPod only; evaluation is CPU.
8. **Untested pins:** `jax[cuda12]` is resolved by pip and frozen after the first smoke run, not before.
9. **The repo must be reachable from Colab/RunPod** (public, or a token).

## 12. Held-out evaluation (pre-registered, committed before training)

- Commands: `scripts/rl_eval.py OUT --policy policy.json` (CPU).
- Thresholds: `docs/rl_phase2_thresholds.yaml`. Eval set: `src/humanoid_rl/eval/eval_commands.yaml`.
- Implemented today: nominal falls, velocity RMS, target and measured limits, speed caps.
- Reported as NOT RUN until built: randomised falls with pushes, the stop test, motion tracking.
