# Stage-2 round 3: raw-speed penalty under the safety gate — NOT ADOPTED (2026-12-03)

**Verdict: stopped at STOP 1 (pre-registered futility rule, plan section 30). Not adopted; p021M stays the stage-2 policy.
No round 4 (plan 30: "Fail -> p021M stays; no round 4").**

- Run: Vast RTX 4090, commit aad71c5, results tar sha256 `cacd1433...b6abae3` (checked on the laptop);
  numbers in [data/rl_stage2/round3/summary.json](data/rl_stage2/round3/summary.json). DEV only; no held-out.
- Change tested: p021M fine-tuned under the in-env safety gate with a per-joint raw-target-speed penalty (weight 2).

| | Step 0 = p021M under the gate (full DEV 537 x 3) | Smoke 5M (partial DEV 40 x 1) |
|---|---|---|
| raw over-speed frames (the measure) | 0.870 (0.863 on the smoke's 40 segments) | **0.851** (needed <= 0.820 to continue; final target <= 0.435) |
| stand 20 s | 1 fall / 0.355 m | 0 falls / 0.036 m |
| root drift / 10 s | 0.668 | 0.663 |
| completion | walk 0.87, turn 0.90, side_step 0.81, kick 0.63, dance 0.72, others 0.80-1.00 | walk 1.0, turn 0.8, side_step 0.6, kick 0.75, dance 1.0, others 0.8-1.0 |
| eval episode length | — | 345 -> 388 (rising), eval reward 19.8 -> 24.6 |

**STOP 1** (`scripts/stage2_stop1.py`, re-run locally on the downloaded results: same verdict): ANSWER N, futility only
(raw over-speed 0.863 -> 0.851, a 1.4 % relative drop; the rule needed > 5 %). The like-for-like completion and episode
length checks did not trigger.

**Reading (not a cause analysis).** Rounds 2 and 3 both learned to stay upright under the gate (stand falls 1 -> 0,
longer episodes) but barely changed what the policy asks for: raw over-speed 0.869 -> 0.863 (round 2) and 0.863 -> 0.851
(round 3) in 5M steps. A bounded penalty of this size does not move it quickly. Not tested: larger weights, longer runs.

**Status.** Version A keeps p021M with its known limits (held-out FAIL on root drift 0.477 and speed caps 0.895; INC-0071
open). Thresholds unchanged.
