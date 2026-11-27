# Day-1 runbook: first Docker / Gazebo run

Written 2026-11-27. **Only `00_preflight` and `00_image` have run on real Docker so far** (see "Day 1, first
attempt"). Everything else was exercised only with stub `docker` / `nvidia-smi` binaries. Times are estimates; the first run replaces them with measured
numbers (each PASS line records what it measured).

## The one command

```bash
cd ~/projects/humanoid && scripts/day1_gazebo_checks.sh all
```

That is all. It:
1. runs `00_preflight` on the host and starts nothing if the machine is not free;
2. builds the image, then runs every check in order, one container at a time;
3. stops at the first FAIL of a **gate** step (`00_preflight`, `00_image`, `01_build`, `03_mock_hw`, `04_spawn`);
4. prints this run's PASS/FAIL lines and exits 0 only if all 11 steps PASS.

While it runs, it holds the rule-4 line in `docs/gpu_lock.md` and removes it on exit or Ctrl-C.

**Ctrl-C / SIGTERM** kill the running step's whole process group (KILL after 1 s), run `docker rm -f humanoid_day1`,
release the lock and exit 130 / 143. With fake docker that takes about 1.2 s; real `docker rm -f` is capped at 3 s.

Other entry points:
- `scripts/day1_gazebo_checks.sh from 01_build`: preflight + GPU lock, then `01_build` through `09_rtf`, with the
  same gates and the same summary/exit code as `all`. Use it to resume after a fixed gate.
- `scripts/day1_gazebo_checks.sh list`: lists the steps.
- `scripts/day1_gazebo_checks.sh 05_builtin_clips 08_stop`: re-runs single steps after a fix (exit 1 if any FAILs).
  Single steps skip preflight and the GPU lock, so check `nvidia-smi` yourself first.
- `scripts/day1_gazebo_checks.sh stop`: removes a stuck `humanoid_day1` container.

## Before you press enter (about 1 minute)

| check | how | `00_preflight` checks it too |
|---|---|---|
| YOLO run finished, GPU free | `nvidia-smi` shows no compute processes | yes |
| no containers running | `docker ps` is empty | yes |
| RAM | `free -m` "available" ≥ 3000 MB (`preflight_min_available_mb`) | yes |
| meshes on disk | `ls src/humanoid_description/meshes/*.STL` (else `scripts/fetch_meshes.sh`) | yes |
| clean tree | `git status` (results land in `docs/results/data/day1/`) | no |

## Steps, expected time, pass/fail

The total is an estimate: about **45–80 min** on the first run, about 25–40 min once the image is cached.
Every step has a hard timeout, so the worst case is 3 h.

| step | what it does | expected | timeout | PASS when (`docs/day1_thresholds.yaml`) |
|---|---|---|---|---|
| `00_preflight` [gate] | host checks above; starts nothing | < 5 s | — | Docker idle, no GPU compute apps, RAM ≥ 3000 MB, meshes present, GPU lock free |
| `00_image` [gate] | `docker compose build sim` → `humanoid/ros:jazzy` | 10–25 min first time, < 1 min cached | 60 min | build succeeds; the image size is recorded (estimate 4.5–5.5 GB) |
| `01_build` [gate] | `colcon build` of every `src/*/package.xml` (8 packages); xacro fixed / floating / mock; `check_urdf` | 3–8 min | 30 min | all packages found, all URDFs valid, `HumanPose` generated |
| `02_unit_in_image` | the host pytest suite on Python 3.12 / numpy 1.26 | 2–5 min | 15 min | 0 failed, 0 errors |
| `03_mock_hw` [gate] | mock hardware (no Gazebo): controllers, then every built-in clip through brain → safety → JTC | 3–5 min | 10 min | JTC + joint_state_broadcaster active; every clip `done`; tracking RMS ≤ 2°, max ≤ 6°, lag ≤ 0.15 s |
| `04_spawn` [gate] | Gazebo headless, pelvis welded, hold | 2–4 min | 10 min | JTC active; all 19 joints within 0.02 rad of 0 for 2 s, after a 5 s settle |
| `05_builtin_clips` | 6 built-in clips in Gazebo via `/humanoid/text` | 4–8 min | 15 min | per clip: tracking RMS ≤ 2°, max ≤ 6°, lag ≤ 0.15 s |
| `06_pose_stream` | 20 s synthetic HMN1 stream → bridge → teleop → safety gate → JTC | 2–4 min | 10 min | latency p95 ≤ 100 ms, tracking RMS ≤ 4°, gate forwards ≥ 80% of ticks |
| `07_safety_gate` | unsafe trajectories straight to `/humanoid/cmd/brain` | 1–3 min | 5 min | each one gets a `rejected` event within 2 s; no controller message |
| `08_stop` | `/humanoid/stop` mid-dance | 1–3 min | 5 min | `cancelled` event; joint speeds < 0.05 rad/s within 0.5 s |
| `09_rtf` | Gazebo `/stats` with the model loaded | 1–2 min | 5 min | mean real-time factor ≥ 0.8 |

Logs for every step are in `docs/results/data/day1/<step>/`: `console.log`, `launch.log`, `controllers.txt`
and the probe JSON. The summary lines are in `docs/results/data/day1/summary.txt` (append-only, one block per run).

## If something FAILs

Look at `docs/results/data/day1/<step>/console.log` first, then `launch.log`. The most likely first-day failures
are listed in `docs/ros_layer.md`:

| where | likely cause | fix to try |
|---|---|---|
| `04_spawn` | pelvis weld via the URDF `world` link | fix the weld |
| `04_spawn` / `05_builtin_clips` | `package://` meshes not found by gz | fix the resource path |
| `05_builtin_clips` / `06_pose_stream` | JTC jitter when streaming at 50 Hz | position controller for camera mode |
| `02_unit_in_image` | numpy 1.26 differences | fix the incompatible code |

Rules while fixing:
- **Thresholds stay as committed.** Changing one after seeing a result needs its own commit with the reason
  (CLAUDE.md rule 2).
- A failure in `02_unit_in_image` is a real bug, or a host/image difference to fix in code. Never fix it by
  editing a held-out test.
- One known flaky test: `test_retarget.py::test_worst_case_frame_time_on_bad_input` (p95 < 33 ms) fails when
  the CPU is busy. On 2026-11-27, during the YOLO run, it measured p95 32–71 ms; earlier, with the machine idle,
  p95 was 15 ms. If `02` fails only on that test, check the load (`uptime`) before suspecting code.

## Day 1, first attempt (2026-11-27 16:28)

`00_preflight` PASS, `00_image` PASS (humanoid/ros:jazzy, 4.98 GB, cached), then `01_build` FAILED in 0.5 s:
"colcon build: Unable to order packages topologically" (every package depended on the others). The script then
hung at `>>> 01_build` and ignored Ctrl-C. Both are fixed and host-tested (`test_package_graph.py`,
`test_day1_runner.py`); colcon itself has not run since the fix. Resume with
`scripts/day1_gazebo_checks.sh from 01_build`.

## Day 1 results (2026-11-27, 17:40–17:58 IST, real Docker, GPU otherwise idle)

Final pass per step (log: `docs/results/data/day1/summary.txt`; steps 00–02 from the `from 01_build` and
`from 02_unit_in_image` runs, 03–09 from the `from 03_mock_hw` run after the fixes below):

| step | result | measured |
|---|---|---|
| 00_preflight | PASS | 5.5–5.8 GB RAM available, GPU free |
| 00_image | PASS | humanoid/ros:jazzy 4.98 GB (cached) |
| 01_build | PASS | 8 packages in 10.2 s, URDFs valid, HumanPose generated |
| 02_unit_in_image | PASS | 383 passed in 47 s (Python 3.12 / numpy 1.26) |
| 03_mock_hw | PASS | all 6 clips `done`, worst tracking RMS 0.03° |
| 04_spawn | PASS | max \|q\| 5e-12 rad over 2 s (suspiciously exact: joints look kinematically held; worth understanding) |
| 05_builtin_clips | **FAIL** | worst RMS 14.9° (dance), max 11.6–101° on every clip, lag ≈ 0.3 s (= the search limit) vs ≤ 2° / 6° / 0.15 s |
| 06_pose_stream | PASS | tracking RMS 1.10°, gate 91%; latency p95 "~52 ms" = 37 ms measured target→cmd + 15 ms **assumed** capture |
| 07_safety_gate | PASS | both unsafe trajectories rejected, nothing sent to the controller |
| 08_stop | PASS | settled in 0.03 s, `cancelled` event |
| 09_rtf | PASS | real-time factor 1.02 (20 msgs) |

Bugs found and fixed on the way (each with a test committed first where host-testable):
package dependency cycle; runner hang / Ctrl-C; `| head` under pipefail (BrokenPipeError); step 02 `-qq`
hid the pytest summary; probe mode request lost before discovery; MotionLibrary SQLite used from the brain
worker thread (every clip failed); probe joint-state race; LAUNCH_ARGS never reached the container (03 had
run Gazebo, not mock hardware).

Open: 05 (Gazebo clip tracking) is a real FAIL against the pre-registered thresholds; mock hardware tracks
perfectly, so the gap is Gazebo-side (controller gains / position interface / JTC interpolation of fast
clips). Not investigated yet. Thresholds unchanged.

## Afterwards

```bash
git add docs/results/data/day1 && git commit -m "day-1 results: <n> PASS / <m> FAIL"
```

Then copy the measured image size, build time and per-step times into `docker/README.md` and this page,
replacing the estimates.
