# INC-0035 / INC-0036 analysis notes (2026-11-28, 22:40–22:50 IST, CPU / mock, no threshold changes)

Question: why does the mock teach check's saved clip stay outside 1.6–2.6 s?

**Inputs:**
- `docs/results/data/teach1/analysis/a_step_speeds.py` → `a_step_speeds.json`. Host-only rebuild of the probe's synthetic demo.
- One extra mock teach run with a passive recorder:
  - `b_recorder.py` → `b_record.jsonl` (27,801 timestamped messages): raw legs, teleop targets, gate commands, measured legs, base pose;
  - analysed by `b_analyse.py` → `b_analysis.json`.
- The existing teach1 run logs have no time series (checks, dialog, 5 s base log lines and the save diagnostics only), so (b) needed this extra recorded run.

## (a) Is the 0.5 s-per-foot synthetic step faster than the leg caps? **No. The demo has a discontinuity.**

Leg caps (`safety.yaml`): hip 5.0, knee 6.0, ankle 6.0 rad/s. Speeds are computed after the save's 0.1 s smoothing.

| | worst joint | peak | × cap |
|---|---|---|---|
| whole demo | left knee | 10.74 rad/s | **1.79** → save slowed to 50 % (1.15^5) |
| same, swing 1.0 s per foot | right knee | 10.15 rad/s | 1.69, barely changes: not the swing |
| **excluding the knee-lift → step transition (frames 51–57)** | left knee | — | **0.74**: the step itself is within the caps |

At frame 54 the demo jumps from the straight-leg stand (end of the knee lift; left knee still 0.15 rad) to the step's start pose with the pelvis 8 cm lower. In one frame (33 ms):

| joint | one-frame jump |
|---|---|
| right knee | 1.015 rad |
| left knee | 0.943 rad |
| left ankle pitch | 0.544 rad |
| right ankle pitch | 0.540 rad |

That jump, not the stepping speed, broke the knee cap and caused "slowed to 50 %" (run 7) and "57 %" (analysis run).

**Root cause: a bug in my probe** (`scripts/teach_probe.py` `demo()`), not a cap or recording problem. Real operator data cannot jump like this.

## (b) Does base_y follow the lagging measured legs? **Partly: the base lags the operator, not the measured legs.**

From the first recording window ('kick', 7.04 s), the time each stage keeps moving after the operator-side raw legs stop (stillness 0.05 rad/s legs, 0.02 m/s base):

| stage | last moving after raw stops | right-knee lag vs raw |
|---|---|---|
| teleop target (low-pass τ 0.12) | +0.365 s | 0.07 s |
| leg-gate command | +0.445 s | 0.10 s |
| measured legs (`/joint_states`) | +0.467 s | 0.14 s |
| base_y (`/humanoid/base/pose_cmd`) | **+0.285 s** | — |

- The base stops 0.18 s **before** the measured legs. In the 0.6 s after the measured legs stop, base_y moves at most 0.0034 m/s, under the 0.02 threshold.
- So base_y does not trail the measured legs.
- It does lag the operator by ~0.29 s, because it is computed robot-side: the foot lock on the measured legs (0.14 s behind), then the pose gate.
- With the legs recorded raw (run 7), that robot-side base tail is the last thing still "moving" when the end trim runs. Hence run 7's `last moving base_y 0.035 m/s`.

**Clip length in the analysis run:** 4.6 s at 57 % ≈ **2.62 s unslowed**, against 2.3 s of demo motion. The excess is ≈ the 0.285 s base tail, plus the smoothing edges.

## Recommended fix for tomorrow (tests first; thresholds unchanged)
1. **Probe fix, in its own commit with this reason, before re-running.** In `demo()`, end the knee lift at knee 0, and lower the pelvis 8 cm smoothly over ≥ 0.3 s before the step. By (a) the step then peaks at ≈ 0.74 × cap, so no slow-down.
2. **Record the base operator-side, like the raw legs.** Teleop already runs a FootLock for the contact height. Publish its xy (from the raw legs) as `/humanoid/base/raw` and record that in teach mode instead of the robot's gated `pose_cmd`. That removes the 0.29 s robot-side tail.
   - Playback still goes through the safety node's BasePoseGate.
   - Expected clip ≈ 2.3 s + smoothing edges (< 0.1 s): inside 1.6–2.6 s.
3. If (2) is not enough, add a base-only end tolerance: base still when < 0.02 m/s for 0.2 s. That needs its own held-out test first.

**INC-0036 relation:** the relative-stillness method (INC-0036) would not have fixed this either. The tails come from the robot-side base and, before run 7, the filtered legs, not from settles near the channel peak.

## Fix applied and verified (2026-11-28, 22:45–22:58 IST, mock)
1. **Probe demo fixed** (f2e7a2b, own commit):
   - the knee lift ends at knee 0;
   - the pelvis lowers 8 cm over 0.3 s;
   - step phases take 0.4 s each.
   Motion is 2.27 s; worst joint 0.84 × its cap (host check).
2. **User-side base recorded.** Teleop publishes a second foot lock run on the RAW legs as `/humanoid/base/raw`. The brain records it instead of the robot's `pose_cmd` (`RosRobot.raw_base`). Playback is unchanged: the safety node's BasePoseGate.
3. **Mock teach check run 8: 8/8, full speed, thresholds unchanged** (`docs/results/data/teach1/mock_run8/`).

| check | run 8 |
|---|---|
| saved | 2.3 s, no slow-down (trimmed 3.8 s / 1.0 s) |
| play | left knee 1.29 rad, base +0.20 m |
| stop during play | moving when stopped; legs at 2.5e-7 rad/s after |
| unsafe refusal | "left knee reaches 2.59 rad, above its limit 2.30" |

INC-0035 and INC-0037 are closed by records INC-0038 / INC-0039.
