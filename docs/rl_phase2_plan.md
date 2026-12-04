# RL phase 2: stage 1 legs-only balance + walking, stage 2 full-body motion imitation (gravity ON)

Flag: `rl_balance_policy` (default **off**, `config/features.yaml`). Status 2026-11-29: **prep only**. No policy has been
trained and no GPU has been used. A tiny CPU run of the full training pipeline is the only "training" so far (§9).

## 0. Design and rules (user, 2026-11-29; supersedes the earlier full-body plan)

1. **Legs-only policy.** The RL policy controls the **12 leg joints** and keeps the robot balanced under gravity:
   - It stands, and walks forward, backward and sideways and turns, tracking a velocity command.
   - **Arms, head and waist stay copied from the webcam** by the existing kinematic retargeting, on top.
   - **The operator's walking intent (`walk.py`) becomes the policy's velocity command.**
   - ~~Stage 2 dropped~~ → **reinstated by the user the same day: see §11** (full motion set, warm start from stage 1,
     curriculum).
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
- Playground 1.1.0 moved to Warp + PyTorch and has no G1 joystick. Stage 2 stays on the stage-1 JAX stack so the
  stage-1 policy can warm-start it (§11).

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

- My earlier GPU-hour guesses (45–110 h, full-body) are **withdrawn**: they were never measured. Stage 2 is now sized
  by a measured speed test into ONE 3–5 h run (§11.6).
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

## 11. Stage 2: full-body motion imitation (user decision 2026-11-29: "do it properly")

### 11.1 Goal and what changes
- The policy tracks a **full-body reference**:
  - live, the webcam retarget;
  - in training and eval, slowed CMU clips.
- It stays balanced with gravity on, over the whole motion set: walk, turn, side-step, wave, arm gestures, squat, lunge,
  kick, dance and small hops.
- Stage 1's legs-only walker stays as the **fallback** (and the default while `rl_balance_policy` is off, nothing
  changes).

### 11.2 Motion set and licences (committed: clip IDs only)
`src/humanoid_rl/eval/stage2_motion_set.yaml`, generated by `scripts/cmu_catalog.py` from CMU's own index text.
Categories are assigned by keyword. Excluded: climbing, playground equipment, floor work, flips, running, and props you
sit on or ride.

| Level | Category | Train | Held-out |
|---|---|---|---|
| 1 | walk | 410 | 102 |
| 1 | turn | 89 | 22 |
| 1 | side_step | 41 | 13 |
| 2 | wave | 6 | 4 |
| 2 | arm_gestures | 101 | 32 |
| 3 | squat | 12 | 3 |
| 3 | lunge | 3 | 1 |
| 4 | kick | 14 | 4 |
| 4 | dance | 68 | 20 |
| 5 | small_hops | 130 | 34 |

- **Held-out:** CMU subjects 35 and 16, whole (pre-registered), plus every 5th clip, to about 20 % per category. A clip
  held out anywhere is excluded from training everywhere.
- Clip-level hold-outs test unseen *motions*, possibly of performers seen in training.
- Keyword categories are approximate (e.g. "squat" includes "walk crouched").
- **Thin categories:** lunge 3+1, wave 6+4, squat 12+3. Their per-category results will have wide uncertainty; I'll
  report the counts with them.
- **Small hops:** clips whose pelvis rises more than 0.10 m are dropped on the data (`hop_height_max_m`). The real hop
  count is known only after retargeting.
- **Licence:** CMU only.
  - Terms as quoted in §6 ("free for use in research and commercial projects"; acknowledgement requested); **the live
    CMU page is still not verified**.
  - No motion data, retargeted clips or clip banks are committed; they live in `data/` (git-ignored), on Drive, or on
    the pod volume.
  - LAFAN1 is not used (non-commercial / no-derivatives).
- **Slowing:** every clip is slowed under the `safety.yaml` caps (`min_time_scale`, 90 % margin), legs included (hip 5,
  knee 6, ankle 6 rad/s). Kicks, dances and hops will look slower than the original performance; that is the agreed
  safety-first trade.

### 11.3 Policy, observation, action, warm start
- **Model:** stock G1 (Playground, 29 DoF) first, like stage 1; G1+ (31 DoF) port after it passes.
- **Observation:**
  - the stage-1 observation;
  - the **current reference frame**: joint targets, root velocity in the body frame, root height, yaw rate;
  - the previous 2 reference frames.

  **No future frames** (`causal_only`, pre-registered): live, the webcam has no future. The stage-1 command slot is
  filled with the reference's root velocity, so a walking reference looks to the warm-started network exactly like a
  stage-1 velocity command.
- **Action:**
  - legs: as stage 1 (around the default pose);
  - upper body: a **residual around the reference** (0 = the kinematic copy).
- **Warm start by network surgery.** Copy all stage-1 weights. Initialise new input columns (reference features) and
  new output rows (upper-body residuals) to zero. The critic is copied the same way. At step 0, stage 2 behaves exactly
  like the stage-1 deployment design: the stage-1 walker under a kinematically copied upper body. Training starts from a
  policy that already balances.

### 11.4 Rewards and curriculum (easy → hard)
- **Rewards** (BeyondMimic / DeepMimic style):
  - tracking terms: joint positions, key-body positions relative to the pelvis (wrists, elbows, knees, feet), root
    velocity, root height;
  - stage-1 balance and regularisation terms (orientation, slip, action rate, limits);
  - early termination when a key body strays beyond a threshold that tightens with the curriculum;
  - a hinge penalty on target speed above the caps.
- **Levels:** 1 walk / turn / side-step → 2 + wave / arm gestures → 3 + squat / lunge → 4 + kick / dance →
  5 + small hops.
- **Promotion:** at least 80 % of the current level's training clips complete with joint RMS ≤ 0.30 rad over the last
  window.
- **Sampling:** 70 % current level, 30 % earlier levels (no forgetting), failure-weighted within a level.
- **Speed anneal:** clips start an extra ×1.5 slower than the cap-limited speed and anneal to ×1.0.
- **Domain randomisation and pushes:** stage-1 ranges, switched on from level 2.

### 11.5 Evaluation (pre-registered in `rl_phase2_thresholds.yaml` → `stage2`, committed before any stage-2 code)
- **Per-category completion:**

  | Categories | Minimum completion |
  |---|---|
  | walk, turn, side-step, wave, arm gestures | 0.95 |
  | squat, lunge | 0.85 |
  | kick, dance | 0.80 |
  | small hops | 0.70 |

- **Tracking:** joint RMS ≤ 0.20 rad (any category ≤ 0.30), keypoint MPJPE ≤ 0.10 m, root drift ≤ 0.30 m per 10 s.
- **Other checks:**
  - stand 20 s: 0 falls;
  - DR + pushes: fall rate ≤ 10 %;
  - limits and speed caps: 0 violations;
  - stop: settles ≤ 1 s, 0 falls;
  - causal-only.
- The evaluator (`rl_eval_stage2.py`) is to be written with the env, against these fixed numbers.

### 11.6 Compute and cost (shared cloud cap ₹1000; every rented minute needs the user's OK)

| Step | Where | Cost | Gate |
|---|---|---|---|
| Stage-2 env, trainer, warm-start surgery, evaluator + CPU tests | laptop CPU | ₹0 | tests first |
| Debug + smoke (5M steps, 4 evals, warm-started) | Colab free T4 | ₹0 | — |
| **Speed test**, about 15 min training + about 10 min setup (about 0.5 h billed) | RunPod **A100 Community** | **0.5 h × the pod's ₹/h** | user OK for that amount (`--speed-test --approved-inr`) |
| **ONE full run** sized to 3–5 h at the *measured* A100 steps/s | RunPod A100 Community | **hours × ₹/h** (from `estimate.json` → `sized_runs`) | user OK; the script refuses unless the same GPU type, 3 ≤ h ≤ 5, cost ≤ approved, approved + spent ≤ ₹1000 |

- Cost per run = billed hours × the pod's current ₹/h. RunPod prices change, and I can't check them from here, so you
  read the price off the pod page when renting (`INR_PER_H`).
- The script prints the exact rupee figure from the measured rate before anything long starts. It also stops itself at
  6 h wall clock, but **the pod bills until you stop it**.
- **Not known until measured:**
  - the A100 steps/s for the stage-2 env (reference lookups and a larger observation make it slower per step than
    stage 1);
  - whether 3–5 h of A100 is **enough** steps for all levels. If the speed test says the budget buys too few steps,
    the honest options are: fewer levels in this run (e.g. 1–3), or a smaller motion set. Not a bigger bill.

### 11.7 Order of work
1. Stage-1 full run on Colab (in progress, ₹0) → stage-1 eval (cell 9) must pass: the warm start needs a good stage 1.
2. Stage-2 env (reference playback, causal obs, residual action, rewards, curriculum), warm-start surgery,
   `rl_eval_stage2.py`, `rl_train_stage2.py`, all with CPU tests (tiny runs like stage 1).
3. Colab free: build the clip bank (training IDs only), debug, smoke run.
4. RunPod A100 speed test: **user OK first**.
5. ONE full run: **user OK first**, sized from the speed test.
6. Held-out stage-2 eval, then the G1+ port and live wiring (MuJoCo), behind `rl_balance_policy`.

## 12. AI layer (after stage 2; NOTES ONLY, no work now; user, 2026-11-29)

**Order:** stage-1 eval → live demo → stage 2 → VLM → text-to-motion → VLN.

**Invariant for every item below:**
- The safety rules stay **outside** every learned or AI component: the safety node (limits, speed caps, self-collision,
  base gates), `stop`, and the arbiter.
- No AI output reaches an actuator except through the safety node.
- `stop` always wins and never goes through an LLM, VLM or VLN.
- Each item gets its own default-off flag and **held-out tests committed before its code**.
- **Scope rule:** Gurdy 3.0's designs are reused **only through what the user provides** (a description or copied
  docs). CLAUDE.md rule 1 forbids reading `~/projects/gurdy3*` from this project.

### 12.1 VLM as a checked second witness
- **Models:** local Ollama `moondream` and `qwen2.5vl:3b`. These are heavy GPU jobs, under the shared GPU lock
  (CLAUDE.md rule 4).
- **Jobs:**
  - **Activity recognition** ("what am I doing?"): a description only; it moves nothing.
  - **Name suggestion** for a taught move: the user confirms or overrides it; the name rules of the motion library
    apply.
  - **Safety check before big moves** ("anyone too close?"). It can only **refuse or postpone** a move, **never trigger
    one**.
- **Failure behaviour:** if the VLM is down, slow or unsure, nothing new happens. Today's behaviour stays: the existing
  checks still run.
- **Held-out tests first:**
  - labelled images and clips for the activities;
  - person-distance cases (near, far, none, occluded);
  - a check that no VLM output can start a motion.

### 12.2 Text-to-motion ("say a move → it performs it")
- **Pipeline:** a pretrained text-to-motion model generates a clip → retarget to G1+ (our code) → slowed under the
  caps → safety filter → the **stage-2 policy tracks it with balance**.
- **Licence:** HumanML3D-trained models (T2M-GPT, MoMask, …) are **research / non-commercial**. The models, their
  weights **and their generated clips** stay local and are **never committed** (CLAUDE.md rule 7). This needs
  enforcement, like `test_no_mocap_data_committed`: no weights or generated clips tracked by git.
- The existing `t2m.py` seam (built-in stub) is the interface.
- **Held-out tests first:**
  - prompts outside the motion set must be refused or clarified;
  - generated clips must pass the safety filter before tracking;
  - nothing is played when tracking would fail the stage-2 thresholds.

### 12.3 VLN in a MuJoCo room ("walk to the table and wave")
- **Scene:** a simple MuJoCo room with named places and objects.
- **Pipeline:**
  - The LLM produces a constrained-JSON route: waypoints by **scene names**, then an upper-body action.
  - The route is validated against the user's words **and** the scene: unknown names are refused; it must be reachable
    and collision-free.
  - Waypoints become velocity commands to the stage-1/2 RL legs, through the base gate.
  - The upper-body action at the goal goes through the safety filter.
- **Grammar:** the same intent-grammar pattern as command mode, including the INC-0044 lesson. A valid JSON plan is
  not a correct plan, so the router's deterministic reading of names and numbers wins where it has one.
- **Held-out tests first:** a blind instruction set (reachable / unreachable / ambiguous / unsafe), with `stop` during a
  route.

## 13. Stage-1 v1 result and v2 (2026-11-29)

**v1** (Colab T4, 202M steps; the run itself is healthy, reward −3.82 → 8.33) **FAILS the pre-registered held-out
eval.** A local CPU re-run of the same `policy.json` reproduces it:

| Check (threshold) | Colab | Local re-run | DEV (v1 baseline) |
|---|---|---|---|
| falls, upper body moving (0) | 4/350 | 3/350 | 1/196 |
| vx RMS (≤ 0.12) | 0.147 | 0.144 | 0.092 |
| vy RMS (≤ 0.10) | 0.121 | 0.120 | 0.111 |
| wz RMS (≤ 0.20) | 0.349 | 0.345 | 0.313 |
| stand drift 20 s (≤ 0.30 m) | 2.44 | 2.41 | 1.04 |
| upper-body copy RMS (≤ 0.10) | 0.117 | 0.096 | 0.123 |
| policy never drives the upper body | PASS | PASS | PASS |

**Root causes** (INC-0047, INC-0050; measured on CPU replays and the per-profile breakdown):
- **Upper-body copy:** the stock G1 **wrist kp is 2.0**. Wrists lag 0.10–0.13 rad RMS; every other upper joint stays
  at 0.014–0.033. Wrist kp 20 → total 0.073 → 0.022 (fixed-base test).
- **Stand drift:** the policy **stands by stepping**: 39 steps in 13 s at zero command, a foot lifted 37 % of the
  time. The gait clock never stops. With the arms held forward (CoM shift) it walks off (2.41 m).
- **wz (and part of vx/vy):** high-frequency **action chatter**, which nothing penalises (Playground G1:
  action_rate = torques = energy = 0).
  - wz power: 78 % is above 3.2 Hz, 51 % above 8 Hz;
  - wz mean is +0.04 against an RMS of 0.25;
  - in 61 % of steps a leg action jumps by more than 0.5.
- **Falls / vx under disturbance:** every fall came during coordinated two-arm moves (arms overhead fast, random
  goals). v1 trained only independent per-joint goals.

**v2** (`--variant v2`, fine-tuned from v1, ~120M steps ≈ 2 h on a Colab T4 at the measured 18,951 steps/s):
- wrist kp 20;
- the gait clock frozen at zero command; the stepping reward only when commanded;
- 25 % zero commands;
- a `stand_vel` cost (−1.0);
- an `action_rate` cost (−0.05);
- symmetric two-arm disturbances (20 % of episodes);
- tracking sigma 0.25 → 0.15, yaw weight 0.75 → 1.0.

Thresholds and the held-out set are **unchanged**.

**Protocol:**
1. Train v2.
2. Run the **DEV** eval (`--dev --variant v2`; `src/humanoid_rl/eval/dev_stage1.yaml`, seeds 500–599 and different
   moves, tunable).
3. Run the held-out eval **once**, only if DEV passes.

The reward weights above are first guesses; DEV decides. CPU checks done: v2 env unit tests 5/5, and a tiny v2
fine-tune from the real v1 checkpoint (with relative paths, after the INC-0051 fix).

**Where to run v2:** Colab free (notebook cells V1–V4, ₹0) or a rented GPU.
- Rented: `scripts/cloud_setup.sh`, then `scripts/cloud_run_stage1.sh --variant v2 --price-per-h P --init-from DIR`.
- The script makes a 2-min speed test first and prints the **measured** steps/s and the projected hours and cost.
- It asks before the full run, then runs DEV → held-out (held-out only if DEV passes) and packs a `.tar.gz`.
- No cost is claimed before that measurement exists.

## 14. Stage-1 v2 DEV result, root causes, v3 (2026-11-30)

**v2** (Colab T4, 121.4M steps fine-tuned from v1, 1.4 h; run check OK). DEV only, so the held-out set is unused:

| DEV check (threshold) | v1 | v2 |
|---|---|---|
| Falls (0) | 1/196 | **0/196** |
| vx RMS (≤ 0.12) | 0.092 | 0.089 |
| vy RMS (≤ 0.10) | 0.111 | **0.089** |
| wz RMS (≤ 0.20) | 0.313 | 0.263 (FAIL) |
| Stand drift (≤ 0.30 m) | 1.04 | 0.74 (FAIL) |
| Upper-body copy (≤ 0.10) | 0.123 | **0.058** (mostly the wrist-gain fix) |

**Turn tracking (INC-0052),** measured with `scripts/rl_diag_stage1.py` (CPU):
- **Steady under-turn.** Achieved ≈ command − 0.25…0.30 rad/s at every size (v2 heading rate: 0.2 → 0.03, 0.4 → 0.12,
  0.6 → 0.30, 0.8 → 0.50, 1.0 → 0.75). That is 2/3 of the dev_turn error.
  - Not physical: the policy turns at 0.75 rad/s when commanded 1.0. Our safety cap is 0.5.
  - Not the arms: the bias is the same with the upper body held.
  - Not a cost equilibrium: the turn costs rise ~0.1 for a possible +0.3 of tracking reward.
  - What happens instead: the instantaneous yaw-rate reward is ~0.5 for *every* command, because the gait wobble masks
    the bias.
  - In-place turns are only ~6.7 % of Playground's command box, and have the largest bias.
- **Pelvis yaw wobble.** 0.19–0.21 rad/s RMS even walking straight; 55–79 % of its power is above 3.2 Hz.
  - It peaks near touchdowns and is only weakly tied to action changes, so it comes from the stepping itself.
  - Random arm goals raise it to 0.36.
- **Reference Playground G1 policy:** NOT tested. No pretrained weights ship with Playground 0.2.0, and training one
  needs a GPU. The closest proxy is v1 with the arms held (Playground's recipe), which under-turns the same way.

**Stand drift (INC-0053, INC-0054),** from an exact replay of the 28 DEV stand episodes (same keys):
- **Reset recovery.** 4 of the 6 failures happen mostly in the first 2 s, before any arm moves. Playground's `reset` gives
  each episode a random ±0.5 m/s base velocity, which the "nominal" eval inherits (INC-0054; evaluator unchanged, a
  decision for the user).
- **Slow walk-off.** The rest is a stepping walk-off while a pose is held (arms-wide: 0.08 m/s mean, 1.03 m in 20 s).
  - The CoM stays inside the support (2–4 cm ahead).
  - A velocity-only stand penalty barely sees 0.08 m/s.
  - Training never held a pose longer than ~2 s.

**v3 = v2 +** (`--variant v3`; no observation change, so it warm-starts directly from v2):
- an integrated heading-error reward (0.5, error clipped at 0.5 rad, reset on command change);
- 15 % pure in-place turn commands;
- a yaw-rate-change cost (−0.5);
- a stand position-anchor cost (−1.0 × distance, clipped at 1 m);
- 30 % of episodes with ~8 s upper-body holds.

The weights are first guesses for DEV to settle.

**Tests:** 6 v3 env tests, all pass on CPU. The 6th, the Brax-wrapper step test, first timed out at 280 s niced behind
Gurdy 3.0's run (INC-0055); re-run with Gazebo idle it passed in 18 s. The cloud speed test also runs v3 end to end
before the cost prompt.

**Run v3** (DEV only; the held-out eval waits for review). Upload one 1.8 MB checkpoint folder; 120M steps.
- Colab: cells W1–W3.
- Vast.ai RTX 4090:
  ```bash
  bash cloud_setup.sh                       # repo, Python 3.12 venv, pinned JAX CUDA-12 set, GPU check
  mkdir -p ~/v2_ckpt && tar -xzf v2_ckpt_000121405440.tar.gz -C ~/v2_ckpt
  bash ~/humanoid/scripts/cloud_run_stage1.sh --init-from ~/v2_ckpt/000121405440 --price-per-h <USD/h> --currency USD
  ```
- What the cloud script does:
  1. a pre-flight (the checkpoint loads; obs 86 = env);
  2. a 2-min speed test, then the measured steps/s, hours and ₹ cost against the shared ₹1000 cap. It stops over the
     cap, otherwise asks y/N;
  3. the full run, then the DEV eval;
  4. packs `~/runs/stage1_v3.tar.gz`.

## 15. Stand-start definition change (INC-0056, user decision 2026-11-30) and re-score

**Decision (option 1):** nominal stand-drift episodes (`stand`, `dev_stand`) start FROM REST: the reset's random base
velocity (qvel[0:6] ~ U(-0.5, 0.5) per axis) is zeroed; pose, joint angles, gait clock, upper-body process and key are
the same reset. Recovery from initial velocity / pushes stays tested by the separate randomised / push checks. Applies to
DEV and held-out alike; the 0.30 m threshold is unchanged. Commit `d2bd9e0` (`--stand-start rest`, default; `random` =
old definition). This changes the eval after results were seen, so both definitions are reported below.

**Re-score (CPU, 2026-11-30).** Moving-command episodes are unchanged by the decision and taken from each policy's
original full run; only the stand episodes were re-run, under both definitions, on the same keys (`key_index` into the
full yaml order). v2 was NOT scored on held-out (DEV only until reviewed). Checks: falls 0, vx 0.12, vy 0.10, wz 0.20,
stand drift 0.30 m, upper-body copy 0.10.

| run | falls | vx | vy | wz | stand drift max (episodes > 0.30 m) | ub copy |
|---|---|---|---|---|---|---|
| v1 DEV, original full run (old def) | 1/196 | 0.092 | 0.111 | 0.313 | 1.043 (23/28) | 0.123 |
| v1 DEV, stand re-run, OLD (random start) | 1/196 | 0.092 | 0.111 | 0.313 | 1.048 (24/28) | 0.123 |
| v1 DEV, stand re-run, NEW (from rest) | 1/196 | 0.092 | 0.111 | 0.313 | **1.623 (21/28)** | 0.123 |
| v2 DEV, original full run (old def) | 0/196 | 0.089 | 0.089 | 0.263 | 0.737 (6/28) | 0.058 |
| v2 DEV, stand re-run, OLD (random start) | 0/196 | 0.089 | 0.089 | 0.263 | 0.991 (6/28) | 0.064 |
| v2 DEV, stand re-run, NEW (from rest) | 0/196 | 0.089 | 0.089 | 0.263 | **0.676 (5/28)** | 0.056 |
| v1 held-out, original full run (old def) | 3/350 | 0.144 | 0.120 | 0.345 | 2.414 (28/35) | 0.096 |
| v1 held-out, stand re-run, OLD (random start) | 3/350 | 0.144 | 0.120 | 0.345 | 2.358 (26/35) | 0.096 |
| v1 held-out, stand re-run, NEW (from rest) | 3/350 | 0.144 | 0.120 | 0.345 | **2.485 (27/35)** | 0.096 |

**Verdicts do not change under either definition:** v1 fails falls, vy, wz, drift (and ub on DEV); v2 DEV passes
falls, vx, vy, ub and still fails wz and stand drift.

**Read with care:**
- The same definition, same keys, run twice gives different numbers (v2 old def: 0.737 in the full run vs 0.991 in the
  stand-only re-run). Episodes are chaotic and the batch differs (full 196-episode batch vs 28 stand episodes); batch
  size was already seen to change per-episode results (exact mechanism not isolated). This run-to-run spread (~0.25 m on the max) is as large as the
  definition effect; compare definitions only within the matched re-runs (rows 2 vs 3, 5 vs 6, 8 vs 9).
- From rest, v2 improves 0.991 -> 0.676 (6 -> 5 episodes over); v1 gets WORSE on DEV (1.048 -> 1.623) and held-out
  (2.358 -> 2.485): v1 stands by stepping in place, so its drift is a walk-off, not reset recovery (INC-0053).
- The remaining v2 failures are the slow walk-off cases (INC-0053), which v3's `stand_anchor` term targets.
Data (git-ignored): `rl_runs/rescore/<policy>_<set>_<rest|random>/`, `rl_runs/rescore/combined.json`.

## 16. v3 on E2E TIR (2026-11-30)

JupyterLab container, image "PyTorch v2.8" (Python 3.12, CUDA 12.9.1, Ubuntu 24.04), 1x A100 40GB, Rs 179/h, no SSH.
Only `/home/jovyan` persists, so both cloud scripts put the repo, venv, uv, caches, checkpoint and runs there (BASE).
The setup never needs sudo. Without git, it fetches the repo and Menagerie (pinned commit) as GitHub tarballs. Without
a working `python3 -m venv`, it uses uv's own Python 3.12. The venv is isolated from the image's torch / CUDA and its
pip settings. JAX uses its own pip CUDA 12 libraries, and setup fails loudly unless a real jitted GPU computation runs.
If that fails, it retries once without the image's CUDA dirs in LD_LIBRARY_PATH. Cost: `--currency INR` (default) is not
converted (`scripts/cloud_cost.py`, tested).
Tested: unit tests, plus a dry run on the laptop without git, without sudo and with a broken `venv` (stub nvidia-smi, no
jax): tarball fetch, both venv paths (system venv and uv) and the env-file retry. NOT tested: the real TIR image, the A100
and the JAX GPU check there.

## 17. v3 on Colab free instead (2026-11-30)

TIR needs 24 h of credit upfront and the spot H100 was unavailable, so v3 runs on Colab free (₹0). Notebook cells:
- **W1:** pre-flight in a CPU subprocess. The v2 checkpoint on Drive loads and its observation size is 86, the same as
  v3's. It also prints whether W2 starts fresh or resumes.
- **W2:** a 120M-step fine-tune from `humanoid_rl/stage1_v2` into `humanoid_rl/stage1_v3`. Checkpoints go to Drive about
  every 6.4M steps; re-running the cell resumes.
- **W3:** DEV eval, stand drift scored from rest.
- **W4:** held-out eval, guarded off (`HELDOUT_APPROVED = False`, and it also needs DEV PASS).

Fixed for this run:
- A session that died after its last checkpoint but before the export now exports on the re-run. Before, it printed
  "already complete" and never exported. Test: tiny CPU train, export deleted, re-run.
- The progress filter in W2 and the cloud script matched `"step"`, but the trainer prints `{'step': ...}`, so no progress
  lines were shown.

## 18. Stage-1 v3 DEV result, causes, v4 pilot sweep (2026-11-30)

**v3 DEV (from-rest stand definition; Colab T4, 121.4M steps, ~24,000 steps/s):** FAIL.

| check (limit) | v2 | v3 |
|---|---|---|
| falls (0) | 0/196 | **2/196** |
| vx (0.12) | 0.089 | 0.088 |
| vy (0.10) | 0.089 | 0.090 |
| wz (0.20) | 0.263 | **0.237** |
| stand drift (0.30 m) | 0.676 | **0.471** |
| upper-body copy (0.10) | 0.056 | 0.062 |

Training reward stopped improving after ~25M steps (then noisy between 3.3 and 6.7). That is the reason for 20M-step
pilots.

**Causes** (CPU replay of the whole DEV batch, `rl_diag_stage1.py --suite devall`, plus `--suite devfalls`):
- **Falls (INC-0057):**
  - Fall 1 is Playground's foot-foot contact termination, not a tip-over. It happened at 0.5 s, with zero command,
    while recovering from the reset velocity: upright, feet 0.10 m apart, 5 touchdowns in 0.5 s.
  - Fall 2 does not reproduce on CPU (the eval ran on a GPU). Its cause is unknown.
- **In-place turn (INC-0058):** a steady offset of -0.25 rad/s (about 70 % of the error), unchanged from v2.
  - The v3 heading reward was saturated: 0.072 during turns, because the error sits at its 0.5 rad clip and
    exp(-0.25/0.1) ≈ 0.08 gives almost no gradient.
  - The offset is roughly constant across command sizes, the pattern of an L1 cost opposing a smooth tracking
    reward. The policy moves its hip yaw less when turning than when walking. This corrects INC-0052, which wrongly
    called that hypothesis refuted. It is now a hypothesis for a pilot to test.
- **Walking-turn and straight-walking wobble (INC-0059):** about 0.24 rad/s, mostly above 3.2 Hz. The v3
  `yaw_rate_change` cost was negligible: 1-3 % of the tracking terms.
- **Stand drift (INC-0060):** only `dev_random` (fast random arm goals) is over the limit. The robot keeps stepping
  (28 touchdowns) and its feet slide 0.73 m while in contact. Playground's `feet_slip` penalises pelvis speed, not
  foot sliding.

**Comparison with published G1 reward recipes** (sources read 2026-11-30: unitree_rl_gym `g1_config.py` / `g1_env.py`,
humanoid-gym `humanoid_config.py` / `humanoid_env.py`):

| topic | ours (v3, Playground G1 base) | unitree_rl_gym G1 | humanoid-gym (XBot) | v4 |
|---|---|---|---|---|
| yaw tracking | exp(-e²/0.15) × 1.0 + heading 0.5 (saturated) | exp(-e²/0.25) × 0.5 | exp(-5e²) × 1.1 + track_vel_hard: exp(-10\|e\|) - 0.2\|e\| (lin+ang) × 0.5 | v4a: + exp(-10\|e\|) - 0.2\|e\| (ang) × 0.5; heading σ 1.0 |
| hip roll/yaw | L1 × -0.25 (Playground) | squared hip_pos × -1.0 | exp deadzone 0.1 rad (default_joint_pos 0.5) | v4b: squared × -1.0 |
| foot sliding | pelvis speed × contacts (-0.25) | contact_no_vel: Σ foot vel² in contact × -0.2 | foot_slip: √\|v_foot\| in contact × -0.05 | v4c: foot vel² in contact × -0.2 |
| feet apart | none | none (contact termination on pelvis only) | feet_distance / knee_distance 0.2 (min 0.2 m) | v4a: max(0, 0.15 - d) × -20 |
| smoothness | action_rate -0.05, yaw_rate_change -0.5 | action_rate -0.01, ang_vel_xy -0.05 | action_smoothness -0.002, base_acc 0.2 | v4c: yaw_rate_change × 10 |
| commands | ±0.5 / ±0.3 / ±0.8, 15 % in-place turns | ±1 / ±1 / ±1, heading command | -0.3..0.6 / ±0.3 / ±0.3 | unchanged |
| pushes | Playground: 0.1-2.0 every 5-10 s | 1.5 m/s every 5 s | 0.2 m/s every 4 s | unchanged |

**v4 ladder** (all warm-start from v3; the observation is unchanged; tests in `test_g1_legs_env.py`):
- **v4a** = v3 + feet distance + heading σ 0.1 → 1.0 + hard yaw-rate term.
- **v4b** = v4a + hip L1 replaced by squared.
- **v4c** = v4b + `yaw_rate_change` × 10 + real foot-slip cost + stand anchor × 3.

Each step adds one hypothesis, so the pilot ranking says which ones help. The weights are first guesses for the pilots.

**Faster iteration** (commit 05a3cdf):
- **Quick DEV probe:** 24 DEV episodes at every checkpoint. Early stop after 3 consecutive probes worse than the best
  (falls, wz + 0.02, drift + 0.05); the best probed checkpoint is exported.
- **Pilot sweep** (`scripts/rl_sweep_stage1.py`): each variant gets a 20M-step pilot and the full DEV eval; only the
  best gets the 120M full run.
- **Where it runs:** Colab cells X1-X4, or `cloud_run_stage1.sh --variants`.
- **Estimated time on a T4 at the measured v3 speed (≈24,000 steps/s):** 3 pilots ≈ 3 × 14 min + 3 DEV evals, then the
  full run ≈ 85 min. The DEV eval time on a T4 has not been measured.

DEV only; no held-out eval; thresholds unchanged.

**Before the v4 sweep (2026-12-01):** the full CPU RL suite that was pending for 97b2b62 passed (85 passed, 1 skipped =
onnxruntime not installed; 40.9 min; log rl_runs/tests/full_rl_suite_20261201.log, git-ignored). Pilot spacing:
pilots get 8 evals (a checkpoint + quick DEV probe every 2.5M steps; the default 20 would mean one every 1M steps,
mostly overhead) and the winner's full run 20 (`rl_sweep_stage1.py --pilot-evals / --full-evals`, trainer `--num-evals`).

## 19. v4 sweep result (Vast.ai 4090), causes from saved data, v5 plan (2026-12-01; committed BEFORE any v5 run)

**Run.** `cloud_run_stage1.sh --variants v4a,v4b,v4c` on a Vast.ai RTX 4090 (commit 2762d55, 43,774 env steps/s, projected
$0.93, actual ~$0.49 because of early stops). Tarball sha256 `8837d7d2…87469`, unpacked by `scripts/rl_review_sweep.py` to
`rl_runs/review/sweep_v4a_v4b_v4c_20261201T071853/` (SHA256SUMS there). DEV only; held-out not opened.

| DEV (196 ep., from-rest stand) | falls | vx | vy | wz (<=0.20) | drift (<=0.30) | ub | failed |
|---|---|---|---|---|---|---|---|
| v3 | 2 | 0.088 | 0.090 | 0.237 | 0.471 | 0.062 | 3 |
| v4a pilot (best probe 8.8M) | 0 | 0.089 | 0.086 | 0.219 | 0.376 | 0.057 | 2 |
| v4b pilot (final 20.6M) | 0 | 0.094 | 0.090 | 0.222 | 0.512 | 0.057 | 2 |
| v4c pilot (best probe 8.8M) | 2 | 0.094 | 0.089 | 0.237 | 0.445 | 0.057 | 3 |
| **v4a full (early stop, best 6.4M)** | 1 | 0.094 | 0.086 | 0.225 | 0.239 | 0.056 | 2 |

v4a won on the rank key (failed checks, falls, sum of metric/limit) = (2, 0, 4.52) vs v4b (2, 0, 5.07), v4c (3, 2, 4.91).

**wz (INC-0061).** Quick-probe wz stayed 0.27-0.30 at EVERY checkpoint of every run (incl. v4c's yaw_rate_change x10):
no reward change in v3/v4 moved it. Split of the v3 DEV error (saved replay `rl_runs/diag/v3_devall.npz`, steady windows):
- It is NOT mainly turning: walking with wz = 0 (fwd / back / side) is already 0.19-0.23; v4 pilots 0.18-0.23.
  Pooled over all walking commands, the oscillation alone is 0.210 rad/s (> 0.20); the per-episode mean error (the
  in-place under-turn, only dev_turn: bias -0.246) adds 0.111. Zero bias would still FAIL.
- The oscillation is broadband: 56 % of its power is above 3.2 Hz (flat ~0.09 rad/s per band from 6 to 25 Hz = the
  50 Hz control rate), 31 % at 1-3.2 Hz (stride, peak ~1.3-1.5 Hz), 13 % below 1 Hz.
- Leading candidate: action chatter. 47 % of leg-action power is above 3.2 Hz, mean |da| = 0.175 per joint per step
  (0.09 rad target change per 20 ms), 5.7 % of steps have a joint jump > 0.5; across walking episodes chatter vs
  >3.2 Hz wz correlates 0.75. BUT within an episode the lagged correlation is only 0.21: a correlate, NOT proven cause.
  The other candidate is contact / solver jitter (`iterations=3`, Euler, see Q5). Separating them needs a sim (P1, P2).
- (a) Reachable: joint range is not the limit (hip yaw +-2.76 rad; actions +-0.5 rad around default); the v2 in-place
  sweep reached 0.755 rad/s at a 1.0 command (rl_runs/diag/v2_turn.json), training commands U(-1, 1). The under-turn is
  a constant ~0.25-0.30 offset, not a ceiling. v4b (squared instead of L1 hip cost) did not reduce dev_turn
  (0.292 vs v4a 0.281): the INC-0058 L1 hypothesis is not supported (bias split for v4 needs replay P4).
- (b) Action rate is not what blocks tracking: its -77/episode is paid (the policy chatters despite it); a stride-
  frequency counter-motion would cost ~0.03 A^2 x 0.05 per step - negligible. The yaw terms are large (tracking_ang_vel
  319, heading 288 per episode); they simply do not see a fix they can learn under this noise floor.
- (c) Published G1 numbers are NOT comparable and the threshold is NOT changed: papers report yaw-rate MAE / steady-state
  error of a base or filtered velocity (e.g. ~0.10-0.11 rad/s, AGILE arXiv 2603.20147 Table 3, HuMBLE arXiv 2610.10489;
  from search snippets, not re-derived), not the RMS of an instantaneous pelvis gyro. Our bias part (0.111) is in that
  range; our metric additionally counts the >3.2 Hz content.
- (d) Playground's own G1 recipe: tracking_ang_vel 0.75 x exp(-e^2/0.25) on the raw gyro, yaw command U(-1, 1) zeroed
  50 % of the time, action_rate 0.0, NO action filter. It has nothing against high-frequency yaw either.

**Fall (INC-0063).** v4a full: dev_random x dev_side, seed 500, at 8.94 s (steady sideways walk 0.15 m/s, random arm
goals). Cause unknown from saved data (only t_end is stored for GPU evals) -> P3. v4c's two falls (dev_reach_up /
dev_waist_twist x dev_side, seed 502, 0.52-0.54 s) have INC-0057's signature (same key = same reset shove, zero command);
v4a/v4b had 0 there.

**Drift noise (INC-0062).** Yes, noisy. The DEV drift is the MAX over 28 stand episodes and is set by the 3 dev_random
ones (bootstrap 10-90 % of the max: v4a pilot 0.20-0.38, v4a full 0.20-0.24). The quick probe (6 stand episodes) is
worse: the SAME v3 checkpoint at step 0 probed 0.907 / 0.697 / 0.701 in the three pilots (GPU non-determinism +
chaos), adjacent checkpoints differ by 0.09-0.25 (median) - but the early-stop tolerance was 0.05 m. ALL FOUR early
stops were drift-triggered, so the "full" 120M run trained 25.6M steps and kept the 6.4M checkpoint by noise. A DEV
drift pass with < ~0.1 m margin is not robust; the DEV episode count is not changed here (no threshold / set changes).

**Q5 solver warning.** Not new. `solver iterations limit reached ... beyond 3` is mujoco_warp's printf when a world hits
`<option iterations="3">` of Playground's G1 XML. It is in every saved local CPU log (e.g. eval_dev_v1 974k lines,
v3_devall 869k) and in the Vast logs (22-29M per training log); the Colab cells grep it out (`grep -v "solver
iterations"`), so their logs show none. Same pinned set on Colab v3 (pip_freeze.txt) and Vast (requirements-train.txt):
mujoco 4.0.1, warp-lang 1.19.0, playground 0.2.0, jax 0.12.1, brax 0.14.2 -> same physics. Vast's own freeze was not
in the tarball (not verified). GPU model changes per-episode results (chaos), not the physics.

### v5 (ONE root-cause fix; gated on the pending replays)
Fix: **action low-pass** a_f = beta * a_f_prev + (1 - beta) * a on the leg motor targets (env + exported runtime; flag
in the export metadata, default off for older policies). Base: v4a, warm start from `full_v4a` checkpoint 000006389760.
Pilots (only beta varies): v5a beta 0.3 (~9.6 Hz cut-off at 50 Hz), v5b 0.5 (~5.5 Hz), v5c 0.7 (~2.8 Hz; may cut into
the stride band). Expected ceiling, honestly: if ALL >3.2 Hz yaw went away, v3's pooled wz would be 0.182 (from 0.237);
partial removal less. Bias (in-place under-turn) is not addressed by v5.
Tooling fix first (own commit, test first): early stop uses falls + wz only (drift removed; probe noise >> 0.05 m).
Gates before renting (CPU replays, need the lock - see PENDING):
- P2 shows a post-hoc filter on the v4a policy (no retraining) lowers >3.2 Hz wz without falls -> v5 as above.
- P1 shows the >3.2 Hz wz mostly disappears with solver iterations 10 -> it is solver jitter, the filter is the wrong
  fix: do not run v5; document and decide with the user.
Cost (4090 at 43,774 steps/s, $0.398/h as on 2026-12-01): 3 x 20M + 120M = 180M steps = 1.14 h + compile ->
projection 1.33 h + 4 x 0.25 h = 2.33 h = **$0.93 (Rs ~87)** upper bound; v4 cost ~$0.49. Spent on cloud so far: ~$0.49.
Stop rule: v5, at most v6; if wz or drift still FAIL on DEV, document honestly and move on to stage 2.

### PENDING - needs the lock (CPU, `nice -n 19`, only when `scripts/gpu_lock.sh status` is free and `docker ps` shows no Gazebo run)
P=rl_runs/review/sweep_v4a_v4b_v4c_20261201T071853/sweep_v4a_v4b_v4c/full_v4a/export/policy.json
- P3 fall + full per-step DEV replay of v4a: `nice -n 19 .venv-train/bin/python scripts/rl_diag_stage1.py rl_runs/diag/v4a_devall.npz --policy $P --variant v4a --suite devall`
  (the GPU fall may not reproduce on CPU, as v3's 6.38 s fall did not).
- P4 turn bias / oscillation split + reward terms vs wz: `... rl_diag_stage1.py rl_runs/diag/v4a_turn.npz --policy $P --variant v4a --suite turn` and `--suite sweep` (-> v4a_sweep.npz).
- P2 post-hoc action filter (flag added 2026-12-01, default off): `... rl_diag_stage1.py rl_runs/diag/v4a_ema05.npz --policy $P --variant v4a --suite devturn --action-ema 0.5` (and 0.3 / 0.7).
- P1 solver jitter (flag added 2026-12-01, default = the XML's 3): `... rl_diag_stage1.py rl_runs/diag/v4a_it10.npz --policy $P --variant v4a --suite devturn --solver-iterations 10`.
- Baseline for P1 / P2 (same suite, no flags): `... rl_diag_stage1.py rl_runs/diag/v4a_devturn.npz --policy $P --variant v4a --suite devturn`.
  All with `CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu nice -n 19` (CPU only; the laptop GPU is not for RL).

**Margin note (user, 2026-12-01).** Even FULL removal of the >3.2 Hz wobble gives ~0.18 rad/s pooled (v3 numbers) vs the
0.20 limit: a thin margin that chaos / GPU differences can eat. And the in-place offset (0.111 pooled; -0.25 rad/s on
dev_turn) is not addressed by v5 at all.

**v6 sketch (offset; NOT run, only if v5 leaves wz failing on the offset).** The under-turn is a near-constant ~0.17-0.30
rad/s for commands 0.2-1.0 (v2 sweep), not a ceiling, and v4b showed it is not the L1 hip cost. Step 1 (CPU, no
training): P4's `--suite sweep` logs every scaled reward term per wz command on v4a - the term whose steady value worsens
with |wz| is the brake. Step 2, ONE fix from that: (a) if a cost term grows with |wz|: scale it down / mask it during turn
commands; (b) if none does (as on v2, INC-0052: costs rose only ~0.1): reward swing-foot yaw placement toward the
integrated commanded heading (the mechanism of an in-place turn is foot yaw per step), keeping v5's filter. Pilots vary
only that term's weight (2-3); same cost envelope as v5 (<= $0.93). After v6: document, move to stage 2.

## 20. v5 gate result + fast-wobble diagnostics (2026-12-01, CPU replays of full_v4a, `nice -n 19`, under the lock)
Data: `rl_runs/diag/gate/` (git-ignored), analysed by `gate_analysis.py` / `wobble_analysis.py` there. DEV seeds only.
**Gate (pre-registered in section 19): FAIL -> v5 (action low-pass) not run.** Same 56 DEV turn episodes:

| replay | falls | wz | >3.2 Hz | 1-3.2 Hz | bias | leg-action jitter at the motors |
|---|---|---|---|---|---|---|
| baseline | 0 | 0.279 | 0.155 | 0.126 | 0.174 | 0.184 |
| low-pass 0.3 | 0 | 0.296 | 0.142 | 0.133 | 0.204 | 0.112 |
| low-pass 0.5 | 6 | 0.321 | 0.147 | 0.154 | 0.220 | 0.078 |
| low-pass 0.7 | 42 | 0.403 | 0.206 | 0.220 | 0.230 | 0.054 |
| solver iterations 10 | 0 | 0.275 | 0.154 | 0.127 | 0.169 | 0.184 |

Cutting the motor jitter by 39-71 % cut the fast wobble by at most 8 %; solver iterations change nothing. Caveat: the
policy was not trained with the filter.
**Arms held still** (`--upper-body-hold`, whole DEV set, same seeds), pooled non-stand wz: arms moving 0.225 (matches
the GPU DEV 0.2246), held 0.204 (still > 0.20); >3.2 Hz 0.151 -> 0.139. Arm motion is a minor part.
**Standing vs walking** (arms held): >3.2 Hz wz standing 0.070 (0.01 touchdowns/s), walking 0.13-0.155 (3.4-4.7
touchdowns/s); |HF wz|^2 1.5-1.6x higher within -20..+80 ms of a touchdown. Most likely cause: stepping / foot-contact
yaw transients of the gait itself (not arms, not action chatter, not solver iterations). Not proven: no contact-model
or gait change was tested.
**P3:** 0/196 falls on CPU (the GPU fall did not reproduce, as v3's did not); stand drift max 0.242 (held 0.105).
**P4 offset:** in-place turning has a dead zone, not a constant offset: achieved heading rate 0.05 / 0.19 / 0.41 /
0.71 / 0.96 for commands 0.2 / 0.4 / 0.6 / 0.8 / 1.0 (mirror for negative); walking turns track better (vx 0.3:
+0.36 / -0.25 for +-0.4). Cost terms that grow with |wz| (0.2 -> 1.0): joint_deviation_hip -0.057 -> -0.141 (largest),
ang_vel_xy, yaw_rate_change, feet_slip, action_rate (each +0.01..0.03). v4b already lowered the hip cost without
fixing the offset, so no single brake is identified.
**Ceiling:** removing the WHOLE bias from v4a's DEV gives 0.198 (limit 0.20); removing bias + all >3.2 Hz gives 0.129.
**Metric note (report only, unchanged):** the eval scores the raw 50 Hz pelvis gyro. The same DEV replay scored on
the heading rate averaged over 0.25 / 0.5 / 1.0 s gives 0.150 / 0.129 / 0.118. Published numbers often use smoothed
or episode-averaged base velocity; they are not comparable with ours. No threshold or metric change.

## 21. Stage 1 closed with a documented limit (user decision 2026-12-01: option C)
Stage-1 policy for stage 2 = **v4a full** (`full_v4a`, checkpoint 000006389760, Vast 4090; no further stage-1 runs).
DEV (196 episodes, GPU): falls 1/196 FAIL (0/196 on the CPU replay), vx 0.094, vy 0.086, **wz 0.225 FAIL** (limit 0.20),
stand drift 0.239 PASS, upper-body copy 0.056. Held-out stage-1 eval: not run (needs the user's go). Thresholds unchanged.
Known limits, carried into stage 2 and the demo:
- **Fast pelvis yaw wobble** (>3.2 Hz, ~0.15 rad/s while walking), most likely gait / foot-contact transients (section
  20, INC-0064). Not action chatter, not solver iterations, arms only ~8 %.
- **In-place turn dead zone:** commanded 0.2 / 0.4 / 0.6 -> achieved 0.05 / 0.19 / 0.41 rad/s; 0.8-1.0 track. Walking
  turns track better.
- **Metric:** the eval scores the raw 50 Hz pelvis gyro; on a 0.5 s smoothed heading rate the same replay is 0.129
  (report only, no metric change).
**Stage-2 / demo item (NOT built; default off, no metric change):** a deployment-side minimum turn command, like Gurdy
2.0's `cmd_vel_min_speed`: a nonzero |wz| command below `wz_min` (about 0.6-0.7 rad/s from the dead-zone numbers) is
raised to `wz_min` with its sign, in the live command path before the policy (behind its own flag in
`config/features.yaml`, limits in `safety.yaml`, through the base gate). It makes small turns happen at a faster rate,
it does not fix tracking, and the eval keeps scoring the raw command.

## 22. Stage-2 plan (2026-12-01; tests committed BEFORE the code; for the user's review)
Design unchanged from section 11 (CMU imitation, causal reference, residual upper body, warm start by surgery,
curriculum levels 1-5, pre-registered `stage2` thresholds). Most of the code exists from 2026-11-29 (cores, env, bank
builder, trainer, held-out evaluator; CPU tests). What changes now:
1. **DEV set** (new, pre-registered: `src/humanoid_rl/eval/dev_stage2.yaml`, 91 clips): every 10th clip of each
   category's sorted train list; removed from training everywhere; never held-out. Thin: wave 1, lunge 1 (lunge
   training drops 3 -> 2), squat 2, kick 2. Same `stage2` thresholds (no DEV-only numbers). DEV first; held-out only
   after the user reviewed DEV (evaluator `--set dev` by default; a bank carries its split and the evaluator refuses a
   mismatch).
2. **Base variant:** the stage-2 env today silently uses stage-1 **v1** settings. It must use the warm start's
   variant (`--base-variant v4a`, checked against the run's DONE), and warm-start from the checkpoint stage 1 was judged
   on (DONE `exported_from` = 000006389760), not the newest one.
3. **Open TODO fixed before any run:** the reference ramp-in exceeded the speed caps in 1.9 % of frames (zero-policy
   eval, 2026-11-29). Ramp length becomes max(0.5 s, largest joint offset / (0.9 x cap)).
4. Judging moves into a pure `judge()` (same rules as the current inline code) so it is tested.
Tests (committed now, failing until the code exists): `test_stage2_dev_heldout.py` (1 data test passes, 13 fail),
`test_g1_track_env_variant.py` (1, jax). Existing held-out stage-2 tests unchanged.
Order: code to pass these (CPU) -> CPU tiny run v4a warm start -> zero-policy DEV sanity (expect: no over-speed) ->
Colab free: build train / dev banks, smoke ->  **user OK** -> rented speed test (Vast 4090, measured cost via
`cloud_cost.py`) -> **user OK** -> one sized run -> DEV eval -> user review -> held-out.
Risks: the stage-1 wobble and dead zone carry into the turn / walk categories (joint RMS and drift, not completion,
are the likely victims); thin categories give wide uncertainty; the stage-2 env speed on a 4090 is unknown.

## 23. Held-out evals (local CPU, under the lock) + parallel bank build (2026-12-01)
- **Stage-1 v4a held-out (official record; user, after the DEV review / option C):** ONE shot, queued for tonight
  (not before 16:30 UTC = 22:00 IST, only when no docker container runs, then the shared lock; CPU, nice 19):
  `CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu nice -n 19 .venv-train/bin/python scripts/rl_eval_stage1.py rl_runs/heldout/stage1_v4a --variant v4a --stand-start rest --policy <full_v4a>/export/policy.json`
  (wrapper `rl_runs/heldout/run_stage1_v4a.sh`, refuses a second run).
- **Stage-2 held-out (NOT queued):** only after the user has reviewed the stage-2 DEV result - the user creates
  `rl_runs/heldout/STAGE2_DEV_REVIEWED`; without it the wrapper refuses. Then:
  `rl_runs/heldout/queue_tonight.sh humanoid:stage2_heldout rl_runs/heldout/run_stage2_heldout.sh <stage2 export>/policy.json`
  = build_motion_bank `--split heldout --fetch --jobs 8` (210 clips) -> check_bank `--split heldout` ->
  `rl_eval_stage2.py --set heldout` (CPU, nice 19). One shot per candidate.
- **Parallel bank build:** `build_motion_bank.py --jobs N` (threads for downloads, atomic `.part` files; processes for
  retargeting, order-preserving -> the same bank for any N); `cloud_run_stage2.sh` passes 16. The first Vast run
  (older code) fetched ~8 clips/min in one process.
- Next for the live loop and the video: `docs/gazebo_policy_plan.md`, `docs/demo_video_plan.md` (plans, for review).

## 24. Stage-2 full run FAIL: balance collapse (INC-0066) + 20M pilot with a bounded speed-cap penalty (2026-12-01)
**Result (202M, `--root-track`, DEV, fixed evaluator):** completion 0.00-0.33 per category (step 0: 0.70-1.00), stand
2 falls, speed_caps 0.040 (step 0: 0.937); joint_rms 0.171 / keypoint 0.063 PASS. Probes (40 seg, 1 seed): 5M fine,
21.3M ~0, partial recovery by 127.8M. Not a smoke-vs-full config difference (only num_timesteps / num_evals differ).
**Cause (INC-0066, also corrects INC-0065):** the unbounded speed_cap penalty (-0.96 per step from the stage-1 leg
chatter) made the per-step reward -0.88 at the warm start, so PPO learned to end episodes early: eval episode length
516 -> 222 (10.6M) -> 69 (21.3M) while the episode reward rose.
**Fix (ONE change, flag `--speed-cap-bounded`, default off, tests 2050a3e before code 4f40098):** speed-cap term
1 - exp(-excess / 50 rad/s) x -1, the unbounded term off. Max cost 0.02 per step vs +0.08 per step of positive reward
at step 0: staying alive always pays; the penalty still grows with the excess. The DEV speed_caps metric is unchanged.
**Pilot (Vast, one rental, reuses the downloaded banks):**
`cloud_run_stage2.sh --price-per-h P --currency USD --warm v4a_warm.tar.gz --banks stage2_banks_v4a.tar.gz
--root-track --speed-cap-bounded --target-steps 20e6 --spent-inr <actual>`. Estimated ~1 h incl. setup ~= $0.40.
**Pre-registered go / no-go (written before the run; no stage-2 threshold changes):**
- Stop 1 (5M smoke): y only if the eval episode length is >= 400 at every smoke eval (collapsed run: 301 at 5.4M).
- GO to a 200M run only if ALL of:
  1. eval `avg_episode_length` >= 400 at every eval through 20M (step 0: 516; collapsed: 222 at 10.6M, 69 at 21.3M);
  2. full DEV at 20M: completion in every category >= step-0 completion - 0.15 (step 0, fixed evaluator:
     walk 0.76, turn 0.93, side_step 0.94, wave 1.00, arm_gestures 0.98, squat 0.80, lunge 1.00, kick 0.70,
     dance 0.77, small_hops 1.00);
  3. stand_20s: 0 falls.
- Otherwise NO-GO: no full run; report and stop. Reported, not gated: speed_caps, root drift, joint_rms, keypoint.
This gate checks only that balance survives fine-tuning. The stage-2 DEV thresholds stay the final judge; held-out
waits for the user's DEV review.

## 25. Stage-2 checkpoint selection on the full DEV set (rule committed 2026-12-01 BEFORE any candidate eval)
**Run:** `--root-track --speed-cap-bounded`; the 20M pilot passed all three section-24 rules on the box; the 200M run
finished (results `rl_runs/stage2_final_20261201/`, sha256 5ccb3856...6e75b61c).
**Candidates (5):**
- the pilot export (21.8M, `pilot20m_scb/export`);
- full-run checkpoints 63.9M, 106.5M and 149.1M (`full/s000/...`, exported locally);
- the full-run export (202.3M).
**Reference:** step 0 (`step0/export`), evaluated in the same batch. It is never a candidate.
**Eval:** local CPU, one evaluator commit for all six. Full DEV: `rl_eval_stage2.py --set dev`, 537 segments x 3 seeds,
the downloaded DEV bank. `nice -n 19`, each eval takes the shared lock on its own, and only when no docker container
runs. (The planned 06:00 IST start time was dropped on 2026-12-01 at the user's request; the evals ran 22:27-01:18 UTC.) The box's own DEV numbers are not mixed in: the box's two step-0 runs
already differed by up to 0.04 in completion.
**Rule (lexicographic, the user's order; `humanoid_rl/stage2/select.py`, tests `test_stage2_select.py`):**
1. most completion categories with completion >= step-0 completion - 0.15 (a missing category does not count);
2. stand_20s: fewer falls, then lower drift_m;
3. lower joint_rms, then lower keypoint_mpjpe;
4. ties: fewer training steps.
Root drift, speed_caps and the stage-2 verdict are reported, never ranked on.
**What happens after:**
- The rule picks one checkpoint. The user reviews its DEV result against the stage-2 thresholds, which are unchanged.
- Held-out runs only after that review, as one shot on that one checkpoint (section 23 wrapper).
- No retraining or re-selection after the held-out result.

**Result (2026-12-02, local CPU, one evaluator commit; `rl_runs/stage2_select/SELECTION.json`). Selected: p021M (pilot, 21.8M).**
Step-0 reference: walk 0.76, turn 0.91, side_step 0.94, wave 1.00, arm_gestures 0.98, squat 0.78, lunge 1.00, kick 0.73,
dance 0.77, small_hops 1.00; stand 0 falls, drift 0.275 m; joint_rms 0.194, keypoint 0.080.

| cand | steps | (1) close | (2) stand falls / drift m | (3) joint_rms / keypoint | root drift* | speed_caps* | verdict* |
|---|---|---|---|---|---|---|---|
| **p021M** | 21.8M | 10/10 | 0 / **0.274** | 0.185 / 0.071 | 0.555 | 0.895 | DEV FAIL |
| f106M | 106.5M | 10/10 | 0 / 0.486 | 0.172 / 0.061 | 0.796 | 0.949 | DEV FAIL |
| f149M | 149.1M | 10/10 | 0 / 0.486 | 0.171 / 0.060 | 0.804 | 0.966 | DEV FAIL |
| f064M | 63.9M | 10/10 | 0 / 0.632 | 0.178 / 0.064 | 0.682 | 0.929 | DEV FAIL |
| f202M | 202.3M | 9/10 (lunge 0.81 < 0.85) | 0 / 0.522 | 0.168 / 0.058 | 0.770 | 0.966 | DEV FAIL |

\* reported, not ranked. Why p021M: four candidates tie on rule 1 (10/10) and on falls (0); p021M has the lowest stand
drift, so rule 2 decides it and rule 3 is never reached. The later checkpoints track better (joint_rms 0.168-0.178 vs
0.185) but drift more while standing and break speed caps more often. Every candidate, step 0 included, has the DEV verdict
FAIL. Held-out has not been run; it waits for the user's DEV review.

**DEV review (user, 2026-12-02):** p021M accepted as the stage-2 policy, with known limits root_drift 0.555 (target 0.30)
and speed_caps 0.895 (target 0), both from the stage-1 legs. Thresholds unchanged.

## 26. Stage-2 held-out, ONE shot on p021M (2026-12-02, local CPU under the lock, nice 19)

Bank `data/mocap/banks/heldout.npz`: 1337 segments, 144 clips, 0 missing; 3 seeds = 4011 episodes (3865 completed, 146
fell or strayed). Run 02:50-04:23 UTC; `rl_runs/heldout/stage2_p021M/result.json` (not committed: derived from mocap).
**Verdict: held-out FAIL** on the same two checks as DEV; every other check passes.

| check | held-out | DEV (p021M) |
|---|---|---|
| completion walk / turn / side_step | 0.982 / 0.979 / 0.972 PASS | close 10/10 |
| completion wave / arm_gestures | 0.997 / 0.989 PASS | |
| completion squat / lunge / kick | 0.957 / 0.967 / 0.969 PASS | |
| completion dance / small_hops | 0.923 / 0.849 PASS | |
| joint_rms (worst category dance 0.195) | 0.175 PASS | 0.185 |
| keypoint_mpjpe | 0.071 PASS | 0.071 |
| root_drift_per_10s | **0.477 FAIL** (target 0.30) | 0.555 |
| stand_20s | 0 falls, 0.274 m PASS | 0 / 0.274 |
| targets_in_limits | 0 PASS | 0 |
| speed_caps | **0.895 FAIL** (target 0) | 0.895 |

Not run by this evaluator: randomised falls (DR + pushes), the stop test, measured joint over-limit (targets only). The
stop test is covered by the version A mock session (thresholds 9f4e9cf). No re-run, no retraining, no threshold change.

## 27. Stage-1 v7 legs retrain (2026-12-02; tests ba6c1aa BEFORE the code; decision rule pre-registered here, BEFORE any run)
**Why.** p021M (stage 2) fails exactly two checks, on DEV and held-out alike: speed_caps 0.895 (limit 0) and
root_drift_per_10s 0.555 / 0.477 (limit 0.30). Both come from the stage-1 v4a legs:
- speed caps: the v4a legs chatter (mean |da| 0.175 per joint per step = ~4.4 rad/s target speed against leg caps of
  5-6 rad/s; 5.7 % of steps jump > 0.5); stage 1 never saw the caps (only action_rate -0.05, which it pays). Stage-2
  step 0 already had 0.937. The bounded stage-2 term (weight 1, 29 joints, sigma 50 rad/s) left p021M at 0.895; only the
  unbounded term fixed it (0.040), and that run collapsed (INC-0066).
- root drift: the stage-2 reference path integrates the commanded velocity along the COMMANDED yaw, so the v4a turn
  dead zone (0.2 / 0.4 / 0.6 -> 0.05 / 0.19 / 0.41 rad/s) and vx / vy errors (~0.09 rms) add up. Stage 1 rewarded an
  integrated HEADING (v3), never the path.
**Stage-1 v4a held-out (not recorded before; ran 2026-12-01 16:36-16:51 UTC, ONE shot, `rl_runs/heldout/stage1_v4a/`):
FAIL** - falls 3/350, vx 0.114 PASS, vy 0.106 FAIL (0.10), wz 0.246 FAIL (0.20), stand drift 0.913 FAIL (0.30), upper-body
copy 0.071 PASS. Worse than DEV (falls 1/196, vy 0.086, drift 0.239): the DEV stand-drift pass was not robust (INC-0062).

**What changes (fine-tune from v4a 000006389760; observation unchanged; every other scale = v4a; `test_stage1_v7.py`):**
| variant | change | hypothesis |
|---|---|---|
| v7a | + `leg_speed_cap` -2.0: mean over 12 legs of 1 - exp(-excess / 1 rad/s), excess over the safety.yaml leg caps | a per-joint, near-count signal (not one summed excess under sigma 50) moves the frame fraction; bounded in [0, 1] -> max 0.04 / step, alive always pays (INC-0065/0066) |
| v7b | v7a + `path_track` +0.5: exp(-\|p - p_ref\|^2 / 0.25^2), p_ref = command integrated along the commanded yaw, restart on a new command, error clipped 1 m | the stage-2 drift reference, learned in stage 1 (positive, bounded; not the linear cost of INC-0065) |
| v7c | v7b with `leg_speed_cap` -4.0 | the weight rung |
One hypothesis per rung, as in v4. Weights are first guesses for pilots.

**Box (Vast.ai).** RTX 4090 24 GB (the v4 sweep box: 43,774 env steps/s at 2048 envs), **>= 8 vCPU** (16 preferred: JIT
compile + the GPU DEV eval are partly CPU-bound; 4 vCPU is too few), >= 32 GB RAM, >= 50 GB disk, CUDA 12 driver,
reliability >= 98 %, price <= ~$0.45/h. Stage 1 needs no banks (MJX on the GPU; no bank build, so more cores buy little).
**Steps.** Pack (local): `scripts/pack_stage1_v7.sh` -> `rl_runs/upload/stage1_v7_pack.tar.gz` + `.sha256` (the v4a
checkpoint + PACK.txt with the pinned commit and box commands). Box: cloud_setup.sh -> checkout the pinned commit ->
`sha256sum -c` -> `cloud_run_stage1.sh --variants v7a,v7b,v7c --init-from .../000006389760 --pilot-steps 20e6
--target-steps 60e6 --num-envs 2048` = pre-flight (checkpoint loads into each variant) -> ~2 min speed test ->
MEASURED projection vs the shared cap -> **[y/N]** -> 3 pilots x 20M (quick DEV probe, early stop) -> DEV eval of each ->
the existing rank key picks the winner -> its 60M full run -> DEV -> tarball -> download -> DESTROY.
**Projected cost (from the v4 measurement; the box re-measures before the y/N):** 3 x 20M + 60M = 120M steps / 43,774 =
0.76 h + 4 x 0.25 h allowance + ~10 min = ~1.9 h x $0.36-0.45/h = **$0.70-0.85 (Rs ~65-80)** upper bound (early stops only
shorten it; the v4 sweep projected $0.93 and cost ~$0.49). Shared cap Rs 1000; last recorded spend Rs 270 before the
stage-2 full run - pass the actual with `--spent-inr`.
**Decision rule (pre-registered; no threshold changes).**
1. On the box: the existing stage-1 rank key (failed DEV checks, falls, summed ratios) picks the pilot for the full run.
   It does not see speed caps or path drift - it is the balance / tracking guard only.
2. Local (CPU, nice 19, under the lock, after the dry runs): stage-2 step-0 DEV (warm-start surgery, no fine-tune) of
   each v7 export (3 pilots + full) and of v4a, one evaluator commit. A v7 candidate is ELIGIBLE only if, vs v4a step 0:
   speed_caps <= 0.5 x v4a's, AND root_drift <= v4a's - 0.10 m / 10 s, AND completion in every category >= v4a's - 0.05,
   AND stand_20s 0 falls. Among eligible: lowest speed_caps, then lowest root_drift, then fewer steps. None eligible ->
   report, keep p021M, stop (no v8 without the user).
3. The eligible winner gets the p021M stage-2 recipe (one 20M pilot, `--root-track --speed-cap-bounded`, section 24
   go / no-go unchanged; needs the user's OK and its own rental), then the section-25 selection rule on full DEV.
   It REPLACES p021M only if its stage-2 DEV has speed_caps < 0.895 and root_drift < 0.555 and passes section-25 rule 1
   and rule 2's 0 falls; the stage-2 thresholds stay the verdict (speed_caps 0 is likely still a FAIL: a penalty
   reduces, it does not zero; only an in-env rate limit would, which is a metric question for the user, not done here).
**Held-out check.** Only after the user's DEV review of the replacement, ONE shot each: stage-2 held-out
(`run_stage2_heldout.sh`) and stage-1 held-out for the v7 legs. Honest limit: both held-out sets were already used once
(v4a, p021M); the v7 changes were designed from DEV numbers and the held-out FAILs on the same checks, so a second look
is not fully blind; results are reported as such.
**Not changed:** thresholds, DEV / held-out sets, the stage-2 recipe, the live loop and the 15:00 dry-run setup.
**Stage-2 note (later):** `--base-variant v7x` builds the stage-2 env on v7x's stage-1 settings, so the leg speed term
and the path term carry into stage 2 next to its own terms; check the step-0 reward split (INC-0066) before the pilot.

## 28. Version A webcam dry runs (2026-12-02 15:20-15:33 IST; diagnostic, not judged; under the lock)
Camera check first (`webcam_net_check.sh`, body_cam `--host 127.0.0.1`): two checks got 0 frames (cause on the Windows
side, not identified; the WSL self-test got 150/150), the third 2616/2616, net p50 1.6 / p99 7.9 ms, capture -> receive
p50 49 / p99 74 ms, ~17 fps. body_cam's preview showed "rtt 8359 ms" at the same time (open: not explained yet).
Data: `docs/results/data/rl_live/webcam_dryrun/run{1,2,3}_{summary,probe}.json`, `run2_fall_timeline.json`.

| | run 1 | run 2 | run 3 |
|---|---|---|---|
| options | WALL=1, 300 s, GUI | WALL=1 EVENTS=1, 120 s, GUI | WALL=1 WALK_XY=1 EVENTS=1, 80 s, no GUI |
| camera fps | 9-10 | 7-9 | **16-18** |
| legs visible (mean) / calibrated | 23 % / no | 35 % / yes | 67 % / no (1 s spread p50 0.26, limit 0.12) |
| tracking ticks / falls | 0 / 0 | 277 / **1** (INC-0071) | 0 / 0 |
| policy rate | ~50 Hz | ~50 Hz | ~50 Hz |
| gate | 2 FALLBACK (1 after the first command) | 216 rate-limited + 2 clamped of 278 tracking ticks; 2 FALLBACK (1 after) | 0 FALLBACK |
| stop | latched, robot kept standing | latched (already fallen) | latched, robot kept standing |
| RTF / safety-node CPU mean / gz-sim CPU | 0.93 / 64 % / 61 % | 0.88 / 27 % / 63 % | 1.00 / 16 % / 56 % |
**Executor (user's rule):** EVENTS=1 wins on safety-node CPU (16-27 % vs 64 %) with no worse FALLBACK or RTF -> tonight's
session uses `EVENTS=1`; the code default stays off. **Not tested:** walking xy (run 3 never calibrated), a stop during
tracking, more than one tracking episode. Stop latency was not measured to the ms (the probe logs 2 s status lines).
**Findings:** (1) the Gazebo GUI halves the Windows capture rate (17 -> 7-10 fps); (2) leg calibration rarely succeeds
at these rates and framings (0.12 rad / 1 s unchanged; not assessed); (3) the only tracking episode fell forward after
the operator leaned (waist pitch to the 0.52 limit) while the gate rate-limited 78 % of the policy's targets
(INC-0071, cause not separated; next: CPU replay of the recorded reference with / without the lean and the rate limit).
**INC-0071 CPU lean replay (2026-12-02, nice 19, no lock; `scripts/rl_webcam_replay.py` -> `run2_replay.json`).** The
recording keeps only the operator's waist angles (no landmarks, no teleop leg / arm targets), so the replay drives the
waist from `op_waist` and holds every other joint at the stand pose, 10 s, deterministic:

| condition | falls | time to fall | max forward speed | gate rate-limited |
|---|---|---|---|---|
| stand (control) | 0 | - | 0.03 m/s | 3 / 500 |
| recorded lean | 0 | - | 0.10 m/s | 57 / 500 |
| waist pitch capped (train p99 = 0.500 rad) | 0 | - | 0.10 m/s | 57 / 500 |
| rate limit off (diagnostic) | 0 | - | 0.10 m/s | 0 / 500 |
| live run 2 (for comparison) | 1 | ~5.5 s | 2.16 m/s | 216 / 278 |
The lean alone does not reproduce the fall. The cap equals the training clip (0.5 rad), so "capped" is identical to
"recorded" - that condition tested nothing new. Still open: the operator's legs / arms reference and live timing.
Needed to go further: record the landmark stream in every dry run (then a full-reference replay is possible).
**v7 box, interim (2026-12-02, user's report) + CPU check of the path term.** Box: Vast 4090 (Quebec, CUDA 13.2),
20,815 env steps/s, projected 1.8 h / $1.17; the first box (driver 12.7) failed every physics call while the old pre-flight
said OK -> `scripts/cloud_preflight.py` (6617d99). All three pilots early-stopped on probe stand drift with the BEST probe
= step 0, so every pilot export and DEV eval is v4a's (wz 0.2264 / 0.2252 / 0.2254); the stage-1 rank key then picked
v7b among three copies of v4a. Probe stand drift (max over 6 from-rest stand episodes; INC-0062: very noisy) is NOT the
stage-2 root drift (moving path, per 10 s). v7a (no path term) also rose 0.215 -> 0.513, v7c (speed -4) worst (0.75, 2 falls):
the leg speed-cap cost, not the path term, is the likelier driver (hypothesis: holding a stance against arm disturbances
needs fast leg corrections). CPU rollout (v4a policy in the v7b env, arms held, no pushes, 5 s each): stand |p - ref|
0.029 m, path_track 0.986; walk vx 0.4: reference 1.99 m (= 5 s x 0.4), robot 1.24 m, error 0.79 m at the end; turn 0.6:
reference yaw +2.99 (= 5 x 0.6), robot +2.79; walk 0.3 + turn 0.4: reference 1.26 m / +1.99 rad, robot 0.78 m / +1.88 rad.
-> no sign / frame / yaw-integration bug: the reference integrates the command exactly and the error is the robot's
under-speed (~60 % of 0.4 m/s from rest). v4a's leg_speed_cap term is 0.205-0.254 (20-25 % of leg joint-steps over a
cap) even standing. Section-27 judgement needs the real v7 checkpoints (keep every `s000/*`), not the probe-chosen exports.
**v7 results in + section-27 candidate list (fixed 2026-12-02 BEFORE any stage-2 eval).** Archives (sha256 verified on
the box and here; box destroyed): `sweep_v7a_v7b_v7c.tar.gz` 419158df...3e37, `v7_all_ckpts.tar.gz` fd3aae3e...b1b1 ->
`rl_runs/review/v7_20261202/`. Box: every pilot best probe = step 0 (= v4a); winner v7b; full v7b early-stopped, best probe
16,384,000 (probe drift 0.151 vs v4a 0.192), its stage-1 DEV: falls 2/196 FAIL, wz 0.2267 FAIL, stand drift 0.448 FAIL.
Because the pilot exports are v4a, section 27's "each v7 export" is replaced by the REAL v7 checkpoints:
1. v4a step 0 (reference, re-run on this evaluator commit);
2. full v7b export (16,384,000);
3-5. the NEWEST checkpoint of each pilot (v7a, v7b, v7c: the last state each training reached before the early stop).
Pilot exports (= step 0 = v4a) are not evaluated. Each: stage-2 warm-start export (stage-1 legs, upper residual 0;
`rl_train_stage2.py --export-warm-start`, own base variant) -> `rl_eval_stage2.py --set dev` (537 segments x 3 seeds), CPU,
nice 19, one at a time, each under the shared lock only when no docker container runs, not before 17:50 IST (Gurdy 4.0).
Eligibility and ranking unchanged (section 27, rule 2).

## 29. Round 2: stage 2 fine-tuned UNDER the safety gate (2026-12-02; tests 73f348a BEFORE the code; rule pre-registered here, BEFORE any run)
**Why (INC-0071).** Live, RLGate (safety.yaml clamps + per-tick rate limit) rate-limited 216 of p021M's 278 targets
before the run-2 fall; p021M never trained with the gate (DEV speed_caps 0.895 = it asks for over-cap speeds on 90 % of
frames). The policy acted on a robot that did not do what it commanded. Fix tried here: put the SAME gate into the
training env, so the policy learns on the commands the robot really receives.
**What changes (flag `--gate-in-env`, default off everywhere; `humanoid_rl/stage2/gate.py`, `test_stage2_gate_in_env.py`):**
- `gate_step` = `RLGate._move` on arrays (clamp, then rate limit from the previous command; tested equal to RLGate);
  limits and caps read through `rl_limits` (URDF + safety.yaml), no numbers in code.
- `G1TrackEnv` gates the 29 targets before the physics step; `raw_targets` (what the policy asked for) and
  `gate_active` are kept; the speed-cap reward term uses the RAW target speed when the gate is on.
- `rl_train_stage2.py --gate-in-env --init-from-stage2 CKPT` fine-tunes from a stage-2 checkpoint (p021M:
  `pilot20m_scb/s000/000021790720`); every other setting = the p021M recipe (`--root-track --speed-cap-bounded`, v4a).
- `rl_eval_stage2.py --gate-in-env` adds `gate.active_frame_fraction` and `gate.raw_over_speed_frame_fraction`.
**Metric note (measured 2026-12-02: the env's 29 speed caps == the gate's caps).** Under the gate the evaluator's
`speed_caps` check measures the GATED command, so it is ~0 BY CONSTRUCTION. It is reported, never counted as evidence
here. The thresholds file is unchanged. **User decision (2026-12-02): a gated speed_caps pass must NOT count
toward stage 2 (it is ~0 by construction); `raw_over_speed_frame_fraction` (the policy's own over-cap requests vs the
same caps) is the real speed measure, reported for every gated eval next to the stage-2 verdict.** A stage-2 verdict
computed under the gate is therefore reported with speed_caps marked "gated, not counted", and the raw fraction instead.
**Arms.** R2a (always): p021M + gate, fine-tune 20M steps. R2b (only if section 27 names an ELIGIBLE v7 checkpoint):
the p021M recipe from that stage-1 checkpoint (`--base-variant v7x`, its own warm start) + gate, one 20M pilot. Each arm
needs the user's OK for its rupee amount (measured speed test -> projection -> [y/N]).
**Baseline B** = p021M evaluated UNDER the gate on the same box and commit (the box's step-0 sanity with
`--init-stage2 ... --gate-in-env`; full DEV 537 x 3). Ungated p021M for reference: completion walk 0.96 / turn 0.97 /
side_step 0.91 / wave 1.00 / arm 0.99 / squat 0.83 / lunge 1.00 / kick 0.77 / dance 0.86 / hops 1.00, joint_rms 0.184,
keypoint 0.070, root_drift 0.548, stand 0 falls / 0.275 m.
**Decision rule (all under the gate, full DEV 537 x 3, the run's FINAL export only - no checkpoint picking on DEV).**
The round-2 policy C REPLACES p021M for version A only if ALL hold vs B:
1. gate `active_frame_fraction` <= 0.5 x B's (the gate intervenes at most half as often: the INC-0071 claim);
2. completion in every category >= B's - 0.05;
3. stand_20s 0 falls, and root_drift_per_10s <= B's + 0.05;
4. joint_rms <= B's + 0.02 rad and keypoint_mpjpe <= B's + 0.01 m.
Reported, not judged: raw_over_speed_frame_fraction, gated speed_caps, the stage-2 verdict (its other checks still apply
and likely still FAIL on root_drift; stage 2 stays FAIL on the thresholds whatever this rule says).
R2b, if run, is judged by the same rule; if both pass: lower active fraction, then lower root_drift.
**Box stop rule.** STOP 1 (after the 5M smoke + partial DEV under the gate): answer N if the smoke's partial-DEV completion
falls > 0.15 below the step-0 sanity's completion ON THE SAME 40 SEGMENTS (all its seeds) in any category (balance broke, as in INC-0066), or the smoke's
last `eval/avg_episode_length` (progress.jsonl) is below half of its first. STOP 2 = the measured cost vs the shared cap.
**Then (only after a PASS and the user's review):** the version-A mock session (thresholds 9f4e9cf, unchanged) with C,
then live only on the user's say. Held-out: one shot, after the user's DEV review (both sets already seen once).
**Fail ->** p021M stays; INC-0071 stays open; no round 3 without the user.
**Not changed:** thresholds, DEV / held-out sets, RLGate, safety.yaml, the live loop.

**Section-27 RESULT (2026-12-02 12:20-16:13 UTC; local CPU, nice 19, under the lock; one evaluator commit af3d01f; full DEV
537 x 3; `docs/results/data/rl_stage2/section27/summary.json`). NONE ELIGIBLE -> p021M stays; no v8 (rule 2).**
| candidate (stage-2 step 0 of) | speed_caps (<= 0.469) | root_drift (<= 0.367) | categories below v4a - 0.05 | stand 20 s |
|---|---|---|---|---|
| v4a 000006389760 (reference) | 0.937 | 0.467 | - | 0 / 0.275 m |
| v7b full 16.4M | 0.909 | 0.465 | none | 0 / 0.282 m |
| v7b pilot 8.8M | 0.924 | 0.447 | kick 0.67 | 0 / 0.274 m |
| v7a pilot 8.8M | 0.918 | 0.462 | kick 0.67 | 0 / 0.278 m |
| v7c pilot 11.8M | 0.879 | 0.450 | turn 0.84, side_step 0.89, small_hops 0.83 | 0 / 0.281 m |
joint_rms 0.194-0.196, keypoint 0.080-0.081 for all. Best speed-cap drop 6 % (v7c, weight -4), at the cost of three
categories; the path term moved root_drift by at most 0.02. The leg-speed / path rewards in stage 1 do not carry into
stage 2's step 0 in a useful amount. Arm R2b of section 29 is therefore not run; round 2 = R2a only.

**Rule fix (2026-12-03, own commit, BEFORE any re-run; no threshold change).** The STOP-1 rule said "the step-0 sanity's
partial numbers", but the box runs step 0 on full DEV only, so they do not exist; the comparison actually made was
partial smoke (40 segments, 1 seed, ~4-5 clips per category) vs full-DEV step 0 (537 x 3), which mixes clip sets. Now:
step 0's completion on the same 40 segments. Applies to future rounds only; the round-2 N below stands.

**Round-2 R2a RESULT (Vast RTX 4090, $0.399/h, 2026-12-03; commit 2cebb70; `rl_runs/review/r2_20261203/`, tar sha256
172ed5d4...): STOPPED at STOP 1 (N, rule as written: side_step 0.778 -> 0.6, drop 0.178 > 0.15). No full run. p021M stays.**
- Baseline B (p021M UNDER the gate, full DEV): gate active 0.869 of frames, stand 20 s 1 FALL / 0.358 m (ungated: 0 /
  0.275), root_drift 0.654 (ungated 0.548). The gate alone makes p021M worse.
- Smoke 5M (partial DEV): gate active 0.863 (rule 1 needs <= 0.435: almost no movement in 5M), stand 0 falls / 0.035 m,
  eval episode length 338 -> 399 rising, 5 categories up.
- side_step like-for-like (same 5 segments): step 0 11/15 = 0.733 vs smoke 3/5 = 0.6 (drop 0.133); one segment
  (05_03#4: 3/3 -> 0/1) decides it. Under the fixed rule this smoke would NOT have stopped - reported, not acted on.
- Reading: the fine-tune learns to live with the gate (stand, episode length) but does not yet ask for slower targets
  (raw over-speed 0.869 -> 0.863). Whether 20M would reach 0.5x is unknown; 5M moved it 0.7 %.

**Round 3 (user, 2026-12-03): LAST, NOT STARTED.** Candidate: a stronger penalty on the RAW target speed under the gate. Only in the Dec 5-6 buffer, only if time allows; its own pre-registered rule and the user's OK for the amount first. p021M stays until then.

## 30. Round 3: stronger penalty on the RAW target speed under the gate (2026-12-03; user decision; tests 26ebc83 BEFORE the code; rule pre-registered here, BEFORE any run)
**Why.** Round 2 (section 29) learned to live with the gate but kept asking for over-cap targets (raw over-speed 0.869 ->
0.863 in 5M). Its only speed signal was the bounded SUMMED excess (sigma 50 rad/s, weight 1): weak and not per joint.
**Change (flag `--raw-speed-penalty W`, default off, requires `--gate-in-env`):** term `raw_speed_count` = mean over the
29 joints of 1 - exp(-max(0, raw speed - cap) / 1 rad/s), weight -W, on the RAW (pre-gate) target speed, caps from
safety.yaml (= the gate's). **W = 2.0** (as v7a). Bounded: at most 2 x dt = 0.04 per step; round-2 eval reward ~0.075 per
step, so alive still pays (INC-0066). Everything else = round 2 (fine-tune p021M 000021790720, `--gate-in-env --root-track
--speed-cap-bounded`, v4a, 20M steps, final export only).
**Baseline B** = p021M under the gate, full DEV, re-measured on the box (round 2 measured 0.869 active, 1 stand fall).
**STOP 1 (after the 5M smoke; `scripts/stage2_stop1.py` prints the verdict, the user answers y/N), on the SAME 40
segments as the partial DEV (step 0 = mean over its 3 seeds):** answer N if ANY of
1. completion in any category falls > 0.15 below step 0's;
2. the smoke's last eval episode length < 0.5 x its first;
3. FUTILITY: the smoke's raw over-speed frame fraction > 0.95 x step 0's (less than a 5 % relative drop in 5M).
STOP 2 = measured cost vs the shared cap.
**DEV criteria (final export, full DEV 537 x 3, under the gate; user decision 2026-12-02: gated speed_caps never counts).
C replaces p021M for version A only if ALL hold vs B:**
1. raw_over_speed_frame_fraction <= 0.5 x B's;
2. completion in every category >= B's - 0.05;
3. stand_20s 0 falls, root_drift_per_10s <= B's + 0.05;
4. joint_rms <= B's + 0.02 rad, keypoint_mpjpe <= B's + 0.01 m.
Reported, not judged: gate active fraction, the stage-2 verdict (its root_drift check likely still FAILs).
**Fail -> p021M stays; no round 4.** Held-out only after the user's DEV review (one shot).

**Round-3 RESULT (2026-12-03, Vast RTX 4090, aad71c5; `docs/results/stage2_round3.md`): STOPPED at STOP 1, NOT ADOPTED.**
Futility: raw over-speed 0.863 -> 0.851 on the same 40 segments (> 0.95 x). Baseline again 1 stand fall; smoke 0 falls,
episode length 345 -> 388. p021M stays; no round 4 (rule as written). Thresholds unchanged.
