# RL phase 2: legs-only balance + walking policy (gravity ON), upper body copied from the webcam

Flag: `rl_balance_policy` (default **off**, `config/features.yaml`). Status 2026-11-29: **prep only**. No policy has been
trained and no GPU has been used. A tiny CPU run of the full training pipeline is the only "training" so far (§9).

## 0. Design and rules (user, 2026-11-29; supersedes the earlier full-body plan)

1. **Legs-only policy.** The RL policy controls the **12 leg joints** and keeps the robot balanced under gravity:
   - It stands, and walks forward, backward and sideways and turns, tracking a velocity command.
   - **Arms, head and waist stay copied from the webcam** by the existing kinematic retargeting, on top.
   - **The operator's walking intent (`walk.py`) becomes the policy's velocity command.**
   - Stage 2 (full-body motion imitation) is **dropped**.
2. **Legs robust to the upper body.** During training the upper body is driven by a **disturbance process**:
   - random goals inside our joint ranges, at most our speed caps;
   - CMU upper-body clips, slowed under the caps.

   The legs learn to balance whatever the operator does with arms and waist. Held-out checks for this were committed
   **before** any training (§7).
3. **Live in MuJoCo** (no sim-to-sim gap). Gazebo stays for the kinematic demo.
4. **Speed caps stay.** Every motion source is slowed under `safety.yaml`, never the reverse.
5. **Budget: cloud hard cap ₹1000 (about $11); prefer ₹0.**
   - Debug and train on **Colab free** first (auto-resume, checkpoints on Drive).
   - **RunPod RTX 3090 Community** is only for the final run, only if Colab is too slow, and only after
     `rl_estimate.py` shows it fits the cap.
   - The expected **rupee** cost is reported first, and nothing paid starts without the user's explicit OK.
   - `scripts/runpod_train.sh` refuses a full run without `--approved-inr N` (N ≤ 1000, and N ≥ the measured
     estimate).

## 1. Architecture (live, phase 2)

```
webcam -> MediaPipe -> retarget (arms, waist, head: kinematic, unchanged) ----------------------> upper-body targets
                    -> walk.py intent (vx, vy, wz) -> base gate (safety.yaml walk caps) -> policy command
policy (50 Hz, 12 leg targets) <- obs: gyro, gravity, command, leg q/qd, UPPER-BODY q/qd, last action, phase
all targets (legs + upper body) -> safety node (limits, speed caps, stop) -> MuJoCo PD actuators (gravity on)
```

- The policy *sees* the upper body (it is measured live) but can't command it.
- The upper-body targets go through the safety node exactly as today.

## 2. Framework

- **Stage 1 uses MuJoCo Playground 0.2.0** (MJX / JAX, Brax PPO), starting from its stock **G1 joystick** example
  (29 DoF, menagerie model).
- Our env is `humanoid_rl/train/g1_legs_env.py`, `G1LegsJoystick`, a subclass with these changes:
  - **action = 12 leg joints**; upper-body actuators get the disturbance targets;
  - pose, stand-still and action-rate costs on the legs only;
  - everything else is Playground's tuned G1 recipe: rewards, pushes, domain randomisation, PPO config, policy MLP
    512-256-128.
- **Command range = our envelope:** |vx| ≤ 0.5, |vy| ≤ 0.3, |wz| ≤ 0.8. 10 % of commands are zero, which teaches
  standing.
- Playground 1.1.0 moved to Warp + PyTorch and has no G1 joystick. It isn't needed now that stage 2 is dropped.

## 3. Models

- **Stage 1a: stock G1 (Playground).** Proves the recipe on the free tier.
- **Stage 1b: G1+ (31 DoF, our MJCF).** `src/humanoid_description/mjcf/g1_plus.xml` is generated from the unmodified
  Unitree URDF, with joint limits = `safety.yaml`.
  - It needs a Playground-compatible variant: named foot/shin/thigh geoms, IMU sensors, a `knees_bent` key.
  - The legs-only design makes the port small. The 12 leg joints are identical; G1+ only adds 2 neck joints to the
    upper body, which the disturbance process drives like the rest.
  - Port after 1a passes.
- The live robot is G1+, so **1b must pass the same held-out checks** before anything is wired live.

## 4. Observation, action, rewards

- **Stage-1 policy observation** (Playground G1 `state`):
  - gyro;
  - gravity;
  - command;
  - all joint angles and velocities (legs **and** upper body, since the upper body is measured live);
  - last leg action;
  - gait phase.

  The critic additionally gets privileged state.
- **Action:** 12 leg position targets around the default pose (Playground action scale).
- **Rewards:** Playground's tuned G1 set:
  - velocity tracking (lin 1.0, ang 0.75);
  - feet air time / phase / slip;
  - orientation;
  - termination;
  - joint limits;
  - hip/knee deviation;
  - pose and stand-still, on the **legs only**;
  - action rate, on the **legs only**.

  To add if the held-out speed check fails: a hinge penalty on leg target speed above the `safety.yaml` leg caps.
- **CPU mirror for G1+ and the live path:** `humanoid_rl/env.py`, the same design in plain MuJoCo. Its observation
  has 85 entries; the action has 12.

## 5. Upper-body disturbance process (`humanoid_rl/disturbance.py`)

- One speed- and range-limited `step()` is shared by numpy (host, eval) and jax.numpy (training).
- **Training modes, per episode:**

  | Mode | Share | Behaviour |
  |---|---|---|
  | hold (default pose) | 20 % | upper body still |
  | random goals | 60 % | per joint: goal uniform in the joint range; speed 20–100 % of the cap; re-sampled about every 0.5–2 s |
  | CMU clip | 20 % | upper-body channels of retargeted **training-subject** CMU clips, slowed under the caps (`build_clip_bank.py`; falls back to random goals without a bank) |

- **Ranges:** our safety-tightened limits (waist yaw ±0.8, roll ±0.35, pitch −0.3..0.5, straight-arm elbow cap …),
  intersected with the model's.
- **Speeds:** at most the `safety.yaml` caps (arms 4, wrists 5, waist 1.5, neck 2.5 rad/s). That is what the webcam
  copy can produce through the safety node.
- **Held out from training:** seeds ≥ 1000 and CMU subjects 35 and 16 (enforced in code: `Generator(split=...)`,
  `build_clip_bank.py`).

## 6. Motion data and licences (only what the licences allow is committed: nothing)

| Source | Licence (checked 2026-11-29) | Used for | Committed |
|---|---|---|---|
| **CMU Graphics Lab Motion Capture Database** (BVH via cgspeed, mirror `una-dinosauria/cmu-mocap`) | "free for use in research and commercial projects worldwide"; acknowledgement requested ("The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217."). **Quoted from the 2010 README in the mirror; the live mocap.cs.cmu.edu page failed to load (TLS) and is not verified.** | upper-body disturbance clips (training subjects); held-out subjects 35 and 16 for eval | **nothing**: data, clip banks and derived files stay in `data/` (git-ignored) or on Drive |
| **Ubisoft LAFAN1** | **CC BY-NC-ND 4.0** (repo `license.txt`, verified): non-commercial; adapted material may not be shared | not needed by the legs-only design (could add locomotion-style upper-body clips later, **local only**) | **nothing, ever**; `fetch_mocap.sh lafan1` requires `--accept-cc-by-nc-nd` |
| AMASS / HumanML3D | research / non-commercial (CLAUDE.md rule 7) | not used | — |
| Unitree G1 (URDF; Playground's menagerie G1) | BSD-3 | models | URDF + our generated MJCF; menagerie is downloaded by Playground, not committed |

- **Enforcement:**
  - `data/`, `rl_runs/`, `*.onnx` and `.venv-train/` are git-ignored;
  - `test_no_mocap_data_committed` fails if a mocap data file is tracked.
- **CMU findings (08_01 walk, local):**
  - the cgspeed frame 0 is an added T-pose (dropped);
  - natural speed is 10 rad/s knees and 10.1 rad/s shoulder yaw, above the caps;
  - `min_time_scale` slows it ×2.81 to fit under them.

## 7. Held-out evaluation (pre-registered: committed before any training)

- **Thresholds:** `docs/rl_phase2_thresholds.yaml` (`fall`, `velocity_tracking`, `limits`, `stop`,
  **`upper_body_disturbance`**).
- **Eval set:** `src/humanoid_rl/eval/eval_commands.yaml`. It has 10 velocity schedules, and **8 upper-body profiles**:
  - none;
  - random goals (seeds 1000–1004);
  - arms overhead fast;
  - arms forward hold;
  - waist yaw sweep;
  - bow;
  - one-arm wave;
  - CMU held-out subjects.
- **Upper-body checks:**

  | Check | Threshold |
  |---|---|
  | Falls, nominal, upper body moving | 0 |
  | Falls with DR + pushes | ≤ 5 % |
  | Velocity RMS while the upper body moves | vx 0.12, vy 0.10, wz 0.20 |
  | Stand drift | ≤ 0.30 m in 20 s |
  | Upper-body copy tracking under gravity | RMS ≤ 0.10 rad |
  | The policy never drives an upper-body actuator | checked, not trusted |

- **Evaluators:**
  - `scripts/rl_eval_stage1.py`: the stage-1 env, batched with vmap + scan; CPU or GPU.
  - `scripts/rl_eval.py`: the G1+ CPU env, after the port.
- **Not implemented yet, reported NOT RUN, never PASS:** DR + push episodes, the stop test, and the CMU held-out profile
  (needs the local clips).

## 8. Safety node gating (unchanged principle: the safety node is the only publisher to actuators)

- **Limits:** the policy's leg targets are inside the `safety.yaml` limits by construction; the evaluator counts
  violations.
- **Speed caps:** kept (decision 4). If the policy's leg targets need faster knees than 6 rad/s at the envelope's edge,
  the **envelope shrinks**; the caps don't grow.
- **Stop:** a balancing robot must not go limp or rigid mid-step.
  - `stop` = command (0, 0, 0) + stand (trained: 10 % zero commands + `stand_still`);
  - the upper-body copy freezes as today;
  - freezing the legs at the measured pose is the fallback only when the policy is off or the robot has fallen;
  - `stop` never goes through an LLM.
- **Base:** with physics on, nothing sets the pelvis pose. `kinematic_base_node` and the foot-lock base stay for the
  kinematic mode (flag off, unchanged).

## 9. Compute plan and costs (measure first)

| Step | Where | Cost | Status |
|---|---|---|---|
| CPU pipeline check: legs env tests + tiny train → checkpoint → resume → export → eval | laptop CPU (`.venv-train`, `JAX_PLATFORMS=cpu`) | ₹0 | see §9.1 |
| Smoke run, 5M steps, 4 evals: **measures steps/s** | **Colab free** T4 | ₹0 | **done: 18,951 steps/s (§9.2)** |
| Full run (200M steps, 2048 envs) | **Colab free**, resumed across sessions | ₹0 (≈ 3.1 GPU-h measured) | next |
| Final run, only if Colab is too slow | RunPod RTX 3090 Community | **reported in ₹ from a measured 3090 smoke run + the current price; user OK first** | not planned unless needed |

- My earlier GPU-hour guesses (45–110 h, full-body) are **withdrawn**: that was stage 2, which is dropped.
- No new guess is given; the smoke run measures throughput.

### 9.1 CPU pipeline check (measured 2026-11-29, laptop CPU, no GPU; toy sizes, no learning claimed)
- Legs-only env tests on the real Playground env: 3/3 pass (12 actions; the policy never reaches an upper-body actuator;
  upper-body targets in range and under the caps).
- Tiny train (8 envs, 3,200 steps): 2 checkpoints, DONE, export 86 → 512-256-128 → **12**. It found that Brax 0.14.2
  needs `jax.device_put_replicated`, which was removed in JAX 0.10 (compat shim in the trainer).
- Resume from a real checkpoint: a new session `s001`, `done_before` 3,200, total 6,400, re-exported.
- `rl_eval_stage1.py` end to end (2 profiles × 2 commands × 1 seed × 3 s): every check computes. The toy policy FAILs,
  as expected.

### 9.2 Colab smoke run (measured by the user, 2026-11-29)
- Tesla T4 (15,360 MiB), 2048 envs: **18,951 env steps/s**, compile 153.9 s.
- So **200M steps ≈ 3.14 GPU-h on Colab free = ₹0**. RunPod is not needed for stage 1.
- The full run uses the same 2048 envs so the estimate holds (Playground's default is 8192). A checkpoint is saved
  about every 10M steps (about 9 min).

## 10. Risks

1. **Colab free limits.** Session length, GPU availability, idle disconnects. Mitigation: checkpoints on Drive and
   auto-resume (each restart is a new session dir; steps are summed).
2. **Speed caps vs dynamic walking** (knee 6 rad/s). Mitigation: shrink the envelope; never raise caps.
3. **Port to G1+** (stage 1b): new XML variant and named geoms; the leg chain is the same.
4. **Policy sees upper-body state it never controls.** Out-of-distribution upper-body poses live could still upset it.
   That's why the disturbance ranges = our retargeting ranges and the held-out scripted worst cases exist.
5. **Licences:** CMU live terms not verified (nothing committed); LAFAN1 not used.
6. **The repo must be reachable from Colab** (public, or a token).
