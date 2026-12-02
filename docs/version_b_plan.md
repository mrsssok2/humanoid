# Version B: the stage-2 policy on Gazebo's own physics (PLAN, 2026-12-02; nothing built, nothing run)

One page, for the user's review. Version A (= L1 in `docs/gazebo_policy_plan.md`) keeps MuJoCo as the physics and
Gazebo as a display. Version B (= L2) runs the SAME policy on Gazebo Harmonic's physics. It is a sim-to-sim transfer and
may fail; its pass / fail thresholds were pre-registered 2026-12-01 (`src/humanoid_rl/eval/gazebo_policy_thresholds.yaml`,
not to be edited) and are judged against the policy's own MuJoCo result on the same 40 DEV segments.

## Entry conditions (all before any B code runs)
1. Version A's mock session PASSES with the chosen policy (p021M today, or the round-2 policy if plan section 29 says so).
   A policy that fails in its own simulator gives no signal in another one.
2. The Gazebo real-time problem is understood: the display-only path alone held Gazebo at RTF 0.46 (2026-12-02;
   root cause open). B needs RTF >= 0.9 WITH contact physics, a harder load. If the cause is not found, B stops here.
3. The user decides B is worth the effort (open decision in the L1 / L2 plan).

## Steps (tests first; flag `rl_live_backend: mujoco | gazebo`, default mujoco; one GPU lock slot)
| # | step | test / gate (committed before the step) |
|---|---|---|
| B0 | Gazebo model = the training model: stock G1 29 DoF (G1+ neck fixed), MJCF masses / inertias / armature / joint damping, foot geoms and floor friction copied from the MJCF; a `gz_ros2_control` EFFORT interface with a PD loop = Playground's actuators (kp / kd per joint from the MJCF, torque limits), 500 Hz physics, 50 Hz policy | host test: generated SDF / URDF numbers == the MJCF (no hand copies); gains read from one source |
| B1 | Open-loop parity: the same recorded 29-target sequence (stand + small leg sine, as the A parity test) into MuJoCo and Gazebo | pre-registered NEW thresholds (TBD before B1: max \|dq\|, base height, foot contact timing); fail on both engines (B2) -> B3 is not run |
| B2 | Engine choice: DART (default) vs bullet-featherstone, ONLY on B1 numbers, decided before B3 | the B1 test on both engines, same thresholds |
| B3 | Policy in the loop: stand 20 s, then the 40 DEV segments, 1 seed, through the version-A graph (policy node -> RLGate -> Gazebo) | `gazebo_policy_thresholds.yaml` as written (completion drop <= 0.15, stand 0 falls / 0.5 m, rms +0.03, keypoint +0.02, 0 safety violations, RTF >= 0.9, latency p99 <= 20 ms, stop settle <= 1 s) |
| B4 | Only if B3 passes: a mock webcam session (recorded landmarks) on B, then live, only on the user's say | version-A mock thresholds, unchanged |

## If B fails (expected outcomes, not promises)
- Contact or actuator mismatch (B1 fails): match parameters further, or accept that A stays the demo. Fine-tuning the
  policy in Gazebo is out of scope (no GPU-parallel Gazebo; the laptop GPU is not for RL).
- B1 passes, B3 fails: domain randomisation of contact / actuator parameters in MJX (a new stage-2 round on a rented
  GPU, its own pre-registered rule and the user's OK for the amount), then B3 again with the new policy.
- RTF < 0.9: no fix is promised; options are headless Gazebo physics + a separate viewer, or a smaller world.

## Cost and load
Rs 0 cloud for B0-B3 (local, CPU physics + Gazebo under the shared lock; one heavy GPU job at a time). Rough effort:
B0 1-2 days, B1-B2 1 day, B3 1 day, all after the entry conditions. A failed B leaves version A unchanged.

## Not covered
The G1+ body in physics (masses differ from the stock G1; plan section 11.3), hands, the real robot.
