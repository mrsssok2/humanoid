# Project 5 — Voice-controlled humanoid (ROS 2 Jazzy + Gazebo Harmonic)

## Hard rules
1. **Scope:** work only inside `~/projects/humanoid`. Never read, write or run anything in `~/projects/gurdy3*`.
2. **Held-out tests first.** Any test that judges a result (accuracy, limits, safety, policy success) is
   committed *before* the code/run it judges. Never edit a held-out test to make a run pass; if a test is
   wrong, fix it in its own commit with a reason in the message, before re-running.
3. **Every new feature behind a default-off flag** in `config/features.yaml` (all `false` on `main`).
   `src/humanoid_bringup/test/test_flags.py` enforces this. Turning a flag on is a deliberate, local act.
4. **One heavy GPU job at a time** (6 GB GPU). Heavy = Gazebo with rendering, Whisper > small, local LLM,
   text-to-motion model, RL training. Check `nvidia-smi` and `docs/gpu_lock.md` before starting one;
   never run two. CPU-only host tests are always fine.
5. **Honest limits.** Report measured numbers, not hopes. State what was *not* tested (e.g. "tested on
   synthetic poses only, not a real webcam"). No "works" without a test or a run log to point at.
6. **Safety filter is mandatory.** Every motion source (camera, LLM/text-to-motion, teach replay, dance)
   publishes to `humanoid_safety`, never straight to controllers.
7. **Licences:** Unitree descriptions are BSD-3 (keep `LICENSE` + attribution). HumanML3D / AMASS and models
   trained on them (T2M-GPT, MoMask) are **research / non-commercial only** — never ship them in a
   commercial build, never commit their data or weights. Meshes are fetched by
   `scripts/fetch_meshes.sh`, not committed.

## Layout
- `src/humanoid_description` — G1+ (31-DoF, `g1_pl.urdf`) upstream URDFs, Gazebo/ros2_control xacro (later).
- `src/humanoid_bringup` — launch files, `flags.py` reader for `config/features.yaml`.
- `src/humanoid_control` — ros2_control configs, command arbitration (later).
- `src/humanoid_teleop` — camera mode. `humanoid_teleop/retarget/` is **pure Python + numpy** (no rclpy):
  MediaPipe world landmarks -> joint angles via direction-matching IK on the real URDF chain.
- `src/humanoid_brain` — voice, LLM planner, text-to-motion, teach mode, voice editing (later).
- `src/humanoid_safety` — limits / rate / self-collision / balance filter + red-team suite (later).
- `third_party/` — git-ignored clones of upstream repos (sparse).
- `docs/plan.md` — stages, risks, prior work. `docs/model_choice.md` — why G1+.

## Host workflow (no ROS needed)
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-host.txt
.venv/bin/python -m pytest            # runs every package's pure-Python tests
```
ROS-dependent code must import `rclpy` only in `*_node.py` files so the cores stay host-testable.

## Conventions
- Robot frame: x forward, y left, z up (REP-103). Angles in radians internally, degrees only in logs/docs.
- MediaPipe world landmarks (x right-in-image = subject's left, y down, z toward camera negative) are
  converted once in `retarget/landmarks.py`; nothing else touches raw MediaPipe axes.
- Commit locally; there is no remote yet.
