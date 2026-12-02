# Stage-2 policy in the live loop: copy-me with physics, through the safety filter (PLAN, 2026-12-01; nothing built)

For the user's review. Nothing here is built, run or tested. Each step gets its tests (and, where a result is
judged, pre-registered thresholds) committed before the code, behind default-off flags.

## Where we are
- **Gazebo today is kinematic.**
  - The `kinematic_walk.sdf` world has zero gravity.
  - The controllers are position controllers at 500 Hz.
  - The base is set by `kinematic_base_node` or the foot lock.
  - Full-body copy-me v1 (11/11) and v2 (mock 7/7) are kinematic: nothing balances.
- **The stage-2 policy is trained in MuJoCo (MJX).**
  - Stock G1, 29 DoF.
  - Playground PD actuators.
  - Euler integration, 2 ms step, solver `iterations=3`, 50 Hz control.
  - Observation: the stage-1 obs plus causal reference frames t, t-1, t-2.
  - Action: 12 leg targets plus 17 upper-body residuals around the reference.
- **The policy is tuned to MuJoCo's contact model.** Gazebo Harmonic's physics (gz-physics, DART by default) differs.
  Running the policy on Gazebo's physics is a sim-to-sim transfer, and it is likely to fail without extra work. The
  stage-1 wobble analysis (plan section 20) showed the gait is sensitive to contact transients.

## Recommended order (lowest risk first)

**L1. MuJoCo physics, Gazebo as the viewer.**
- The same ROS graph as today.
- A `mujoco_sim_node` steps the MuJoCo model, with gravity on, at 500 Hz. It publishes `/joint_states`, the IMU and
  the base pose.
- Gazebo shows that state kinematically, reusing the set_pose path of the kinematic mode.
- Caption: "physics: MuJoCo, rendering: Gazebo". This is honest, and it is the policy's own simulator.

**L2. Native Gazebo physics (research step, optional).**
- The policy runs against Gazebo's own physics.
- Gate first: replay the stage-2 DEV clips in Gazebo against a pre-registered sim-to-sim threshold set (a new
  `gazebo_policy_thresholds.yaml`, committed before the run).
- If it fails, L1 stays the demo, and fixing the transfer becomes its own decision. Options: domain randomisation of
  contact parameters in training, or matching gz-physics settings.

## Live data path (both L1 and L2)
```
webcam (Windows) -> MediaPipe -> UDP 9871 -> landmark_bridge_node -> retarget (arms, waist, legs, pelvis; unchanged)
  -> stream gate (safety.yaml caps: the LIVE reference is clamped, it cannot be time-scaled like a clip)
  -> reference builder (causal: frames t, t-1, t-2; root velocity / height / yaw rate from the foot-lock base estimate)
  -> stage2_policy_node (50 Hz, numpy runtime/mlp.py; obs from MEASURED /joint_states + IMU + last action)
  -> 29 targets -> safety node (limits, speed caps, capsule self-collision, arbiter: stop wins) -> actuators
```
- **Single gate.** The safety node stays the only publisher to the actuators. The policy node publishes to the
  safety node's input, never to the controllers.
- **Stop.**
  - `stop` swaps the reference for "stand" (zero root velocity, default upper body), so the policy holds the stand.
  - It never depends on an LLM.
  - If the robot falls (pelvis height or tilt past limits), the policy is switched off and the legs freeze at the
    measured pose. This is the fallback from plan section 8.
- **Flags, default off:**
  - `rl_stage2_live`;
  - `rl_live_backend: mujoco | gazebo`;
  - `rl_min_turn_command`: the deployment-side minimum turn command from plan section 21; no metric change.

## Steps (tests first; numbers marked TBD are pre-registered before the step is built)
1. **Obs parity (CPU).**
   - `humanoid_rl/runtime/obs_builder.py` builds the policy observation from ROS-shaped state.
   - Test: on recorded MuJoCo states it must equal the env's observation (tolerance 1e-5).
   - The same for the reference features from a recorded retarget stream.
2. **Policy node (no rclpy in the core; `rclpy` only in `*_node.py`).** Test: replaying a DEV clip through the node
   gives the same actions as the evaluator.
3. **`mujoco_sim_node` (L1).** Host test: recorded leg and upper targets produce the same trajectory as the env.
4. **Mock live session (no webcam).**
   - Recorded webcam sessions (`scripts/live_record.py`), replayed through the full graph in MuJoCo.
   - Pre-registered: falls, joint RMS vs the clamped reference, end-to-end latency (TBD ms), stop settle ≤ 1 s,
     0 safety violations.
5. **Live webcam, L1.**
   - Labelled sessions; the same thresholds as step 4.
   - Report honestly: live references are noisier than mocap (DEV used clean CMU clips), and the reference speed is
     capped.
6. **(Optional) L2 sim-to-sim gate**, as above.

## Decisions
- **Robot model (user, 2026-12-01): physics on the STOCK G1** (the model the policy was trained on, 29 DoF), with the
  G1+ neck moved kinematically (not part of the policy). Every scene is captioned honestly ("stock G1 physics, G1+ neck
  kinematic"). Porting the policy to G1+ masses comes later (plan section 11.3).

## Open decisions for the user
- **L2 or not.** L1 already gives a physics-based live demo. L2 costs real effort and may fail.
- **GPU budget (one heavy job at a time).** Gazebo rendering takes the lock. MediaPipe runs on Windows. Policy and
  MuJoCo run on the CPU (numpy MLP, a 2 ms step). The whole live demo therefore needs one lock slot.

## Risks
- **Live reference quality.** Jitter and noise in the reference, and the root velocity estimated from the feet. The
  policy has only seen clean, cap-slowed mocap.
- **Known stage-1 limits inherited** (plan section 21):
  - fast yaw wobble;
  - in-place turn dead zone;
  - wz 0.225 vs the 0.20 limit.
- **Stage-2 quality is unknown** until its DEV and held-out results exist; this plan starts only after them.

## Status of version A (= L1), 2026-12-02: built; first mock session and Gazebo display check both FAIL
- **Built (tests first: 8e42c8e, wrong-test fix 4bdd70b, code 9dc4c15; flag `rl_stage2_live`, default off):**
  - `runtime/obs_layout.py`: layout 86 + 109 = 195, stock 29 joints in Playground order, neck excluded.
  - `runtime/live_obs.py`: builds the observation in the env's order of operations.
    - The phase is read before its update and freezes at zero command (v4a).
    - `command` comes from the frame before the push.
    - The obs carries the leg action from k-2 and the upper-body action from k-1.
  - `runtime/live_reference.py`: G1+ retarget -> stock 29 joints (the neck is split off); root velocity from the
    foot-lock base in the motion bank's convention.
  - `runtime/stage2_policy.py`: numpy actor; targets built as in `G1TrackEnv.step`; stop -> stand (latched);
    fall -> off.
  - `humanoid_safety/rl_gate.py`: limits from the URDF + safety.yaml; stop always wins; after a stop only "stand"
    targets stamped later pass; a fall freezes at the measured pose. The safety node is the only publisher of
    `/humanoid/rl/actuator_cmd`, and with the flag on it skips the kinematic camera outputs.
  - `live/stage2_policy_node.py`: publishes only to the safety node.
  - Caption string. Version B thresholds pre-registered: `src/humanoid_rl/eval/gazebo_policy_thresholds.yaml`.
- **Done under our lock, 2026-12-02 (CPU, nice 19; still no ROS / Gazebo run):**
  1. `scripts/gen_live_defaults.py` -> `src/humanoid_rl/config/live_defaults_v4a.json` (joint order = STOCK_G1_JOINTS).
  2. Obs-parity test (`HUMANOID_LOCK_TESTS=1`) PASSED: 12 `G1TrackEnv` steps, atol 1e-5. Limits: zero actions and a
     constant command; the action-history order is covered by host tests only.
  3. MuJoCo sim (tests first aecfde1; wrong-test fix 7fd0bd2): `runtime/mujoco_sim.py` (CPU MuJoCo, ctrl = targets,
     10 substeps as the env), `live/mujoco_sim_node.py` (listens only to `/humanoid/rl/actuator_cmd`, publishes only
     `/humanoid/rl/sim/*`), `scripts/gen_live_sim_model.py` (exports the env's own model as MJB under `rl_runs/live/`,
     git-ignored; wrist kp 20 on all 6 wrist actuators checked). Gated parity vs the training backend (warp), 50
     steps from the keyframe (standing + small leg sine): PASSED, measured max |dq| 0.0097 rad (limit 0.05), max
     |dz| 0.0001 m (limit 0.01). Not measured: long horizons, contacts while stepping, the policy in the loop.
- **Display path + mock runner built (tests first 2985e74 / fc1ec79, thresholds 9f4e9cf, code 3a85055 / 5691987 / e581558).**
- **First runs, 2026-12-02 (policy p021M; both FAIL; thresholds unchanged):**
  - **Mock session** (in-process loop -> RLGate -> CPU MuJoCo, 40 DEV segments, 1 seed, under the lock, nice 19;
    `docs/results/data/rl_live/mock/result.json`): **MOCK FAIL.**
    - PASS: stand 20 s 0 falls / 0.048 m; safety violations 0; track after stop 0; stop falls 0; policy p99 0.96 ms.
    - FAIL completion drop (gated vs ungated, max 0.15): dance 0.183, from one segment (05_02#1 gated 0.27 vs 1.00);
      side_step 0.12 (05_03#3 gated 0.40) and turn 0.06 pass. Every other category 0.
    - FAIL stop settle: 0 of 10 stops brought all 29 joints within 0.05 rad of the stand pose within 1 s (none
      within the 3 s recorded). No fall, and no track target passed after a stop. Not yet measured: the residual
      deviation per joint (a stepping-in-place stand policy is the leading hypothesis, unconfirmed).
  - **Display check** (Gazebo + ROS, 60 s, under the lock; `docs/results/data/rl_live/display/`): **DISPLAY FAIL.**
    - PASS: caption published; neck violations 0.
    - FAIL: real-time factor 0.082 (min 0.9; earlier Gazebo runs 0.72-0.95), joint err p95 0.193 rad (max 0.05),
      base err p95 0.038 m (max 0.03).
    - The policy reported `fallen` on 210 ticks and the gate `fallen` 238 / `blocked` 61: the MuJoCo robot fell
      in the ROS loop, which the in-process mock (0 falls standing) did not. MuJoCo published only 218 samples
      (about 5 s of sim time in 60 s wall).
    - Root causes NOT found yet (no incident record until they are). Hypotheses to test: (a) the ROS hop
      sim -> policy -> safety node -> sim adds 2-3 ticks of action latency the policy never saw in training;
      (b) the new nodes on sim time load the machine or Gazebo (4 Python nodes on a 1 kHz /clock).
  - Not tested: webcam / MediaPipe (DEV mocap and a synthetic stream stand in), the on-screen caption, walking
    references in Gazebo.
- **Stand-only gate rule (user-confirmed 2026-12-02, with conditions; tests a5ee7f9, code below).** A STOP NOW RELIES ON
  THE RL POLICY TO STAY UPRIGHT. That is a physical fact for a humanoid: the stock G1 cannot stand on a PD hold
  (it falls in ~1.5 s, INC-0067), so "freeze" is not a safe state. After a stop, and whenever the mode is not camera,
  the gate passes only the policy's "stand" targets:
  - (a) every joint limit and speed cap in safety.yaml still applies (nothing loosened);
  - (b) only fresh stand targets pass: none for `rl_stand_fresh_s` = 0.1 s (safety node parameter, checked by a
    watchdog on the steady wall clock) -> FALLBACK = PD hold at the last command the gate passed, logged ("RL gate
    FALLBACK #n"); the policy reporting fallen -> freeze at the measured pose. The fallback will not keep the robot up;
    it only bounds what the actuators are told;
  - (c) the stand comes from the policy's own stand frame (zero reference), never from operator data (tested: the stand
    output does not change with the operator reference; the policy node tracks only in camera mode);
  - (d) a stop latches; tracking resumes only after an explicit release (a mode message after the stop, i.e. the
    operator selecting camera mode again).
- **Diagnosis + fix, 2026-12-02 (user's split: CPU first, then Gazebo display-only):**
  - ROS loop WITHOUT Gazebo, wall clock (`scripts/rl_loop_check.sh`): 50 Hz, no starvation; the command reached the
    sim 2 ticks late (hops 19 / 10 / 10 ms, DDS ~1 ms) and the policy was `fallen` on every tick.
  - In-process delay probe (`scripts/rl_loop_diag.py`, 40 DEV segments): 0 / 1 / 2 / 3 ticks -> 2 / 2 / 13 / 25 falls.
  - INC-0067: the sim stepped before the policy's commands passed the gate (blocked until camera mode; a stop sends
    mode_manager to idle); the G1 falls on the PD hold in ~1.5 s. INC-0068: the 2-tick delay came from timer-phased
    nodes. Fix 05ab4b9 (tests 82218d2): gate stand-only when not allowed / stopped (fresh "stand" targets pass, track
    never), `engaged`; sim waits for the first command; sim + policy on the wall clock, policy event-driven per sim
    state, safety node gates each target on arrival. Verified: e2e 1.00 tick (training timing), no fall through stand /
    track / stop; synthetic landmark stream -> bridge -> teleop full body -> policy: 975 frames tracked, no fall.
  - Gazebo display check after the fix (thresholds unchanged): DISPLAY FAIL, but the robot no longer falls: base err
    p95 0.0014 m PASS, caption PASS, joint err p95 0.077 rad FAIL, neck violations 2 FAIL, RTF 0.476 FAIL.
  - Display-only replay of a recorded MuJoCo stream (no policy / sim node): RTF 0.457 (feet raised 5 cm clear of the
    floor: 0.493), joint err p95 0.24-0.25: the display path itself holds Gazebo near half real time; floor contact is
    not the cause. RTF root cause still open (no incident yet). The RL loop no longer depends on Gazebo's clock.
  - Stop settle (measured, test unchanged): within 3 s the robot is still (max |qd| <= 0.06 rad/s; ROS 0.0013), but
    held 0.05-0.135 rad off the nominal stand pose, mostly ankle pitch / roll (in-process 9/10 stops ~0.09 rad,
    05_03#0 0.22 rad). Question for the user: the 0.05 rad criterion vs a still, balanced stand.
  - Dance drop: segment 05_02#1 gated 0.27 vs ungated 1.00; the gate rate-limited 32 of the 135 ticks before the fall
    (no clamps); ungated it exceeded the caps on 28 ticks.
  - Front-end limits for a live session: teleop sends pose_request x = y = 0 (the base xy comes from the safety node's
    foot lock), so the policy gets no forward / side velocity from the operator (turning and height only); leg
    calibration needs < 0.12 rad spread over 1 s (synthetic 5 mm landmark noise never calibrates).
- **Mock session re-run ONCE after the settle-test fix (1779c3a; thresholds otherwise unchanged): MOCK FAIL.**
  `docs/results/data/rl_live/mock/result_r2_settle_fix.json`. The policy's stand pose (DEV 20 s stand, last 1 s) is
  0.090 rad from the nominal default at most. Stop settle (within 0.05 rad of it AND every |qd| <= 0.05 rad/s): 0.80,
  1.08, 1.08, 1.10, 1.18, 1.20, 1.26, 1.32, 2.32 s and never (05_03#0, ends 0.151 rad off): only 1 of 10 within 1.0 s
  -> FAIL. Completion drop unchanged (dance 0.183, one segment) -> FAIL. Stand, violations, track after stop, stop
  falls, latency PASS. rl_live_walk_xy cannot change this run (the in-process mock feeds the DEV root velocity
  directly); the flag is exercised only through ROS.
- **Gazebo RTF solved (INC-0069, time-boxed): the 1 ms physics step of the kinematic world.** Display-only world
  `worlds/kinematic_walk_display.sdf` (4 ms step, ground without collision; launch `rl_display_world`, default true
  under rl_live). Replay RTF 0.457 -> 0.999; **display check with the policy: DISPLAY PASS** (RTF 0.987, joint err p95
  0.042 rad, base err 0.0006 m, neck 0, caption; thresholds unchanged; `docs/results/data/rl_live/display_world/`).
  Not tested: the on-screen caption; the safety node uses ~90-97 % of one core (Python) during the session.
- **Walking xy (flag `rl_live_walk_xy`, default off; tests 1d5c352, code 26e4e92):** xy from `/humanoid/base/raw`,
  yaw / height from pose_request, velocity over the real camera-frame interval. ROS front end with the flag on
  (synthetic stream; it does not walk, so this shows only that the path runs): 1134 frames, 50 Hz, e2e 1.0 tick, no fall.
- **Webcam dry run (one command): `scripts/rl_webcam_dryrun.sh`** (`WALK_XY=1` for the walking flag). Under the lock:
  Gazebo GUI (display world) + MuJoCo + policy + bridge + teleop full body; status line every 2 s (frames, leg
  visibility, 1 s raw leg-angle spread vs the 0.12 rad calibration limit, calibrated yes/no, mode, policy status);
  records `record.jsonl` (live_record.py); one stop 12 s before the end. Output git-ignored under
  `rl_runs/live/webcam/<stamp>/`. Self-test with the synthetic stream (GUI off, 60 s): calibrated at 0.8 s, spread
  p50 0.024 rad, tracked, stop -> stand. Not tested yet: a real webcam, the GUI.
- **Known risk, to be measured, not fixed by loosening caps:**
  - The gate rate-limits the policy's leg targets to the safety.yaml caps. Training never did that (the final DEV
    speed_caps value is 0.895: leg targets exceed the caps in most frames), so live balance may suffer.
  - The live command lags the reference by one frame, exactly as in training.
