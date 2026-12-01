"""Stage-2 checkpoint selection on the full DEV set (rule committed 2026-12-01 BEFORE any candidate is evaluated;
plan section 25). The user's order, applied lexicographically:
  1. most completion categories within 0.15 of step 0 (completion_c >= step0_c - 0.15; a missing category does not count);
  2. stand_20s: fewer falls first, then lower drift_m;
  3. lower joint_rms, then lower keypoint_mpjpe;
  ties -> fewer training steps.
Root drift, speed_caps and the pass / fail verdict are reported, never used to rank. Step 0 is evaluated in the same
batch (same machine, same evaluator commit) and is the reference only, never a candidate.

Spec humanoid_rl.stage2.select:
  TOL = 0.15
  completion(result) -> {category: value} from result["checks"]["completion_<category>"]["value"]
  n_close(result, step0, tol=TOL) -> int
  key(result, step0, steps, tol=TOL) -> tuple (smaller = better)
  rank(cands: {name: (steps, result)}, step0, tol=TOL) -> [names, best first]
      (ValueError for a candidate named "step0" or with 0 steps: step 0 is the reference)
"""
from __future__ import annotations

import pytest


def res(comp, falls=0, drift=0.3, jrms=0.18, kp=0.07):
    checks = {f"completion_{c}": {"pass": v >= 0.9, "value": v} for c, v in comp.items()}
    checks.update(joint_rms={"pass": True, "value": jrms}, keypoint_mpjpe={"pass": True, "value": kp},
                  stand_20s={"pass": falls == 0, "value": {"falls": falls, "drift_m": drift}},
                  root_drift_per_10s={"pass": False, "value": 9.9}, speed_caps={"pass": False, "value": 0.9})
    return {"verdict": "DEV FAIL", "checks": checks}


STEP0 = res({"walk": 0.77, "turn": 0.93, "squat": 0.78, "kick": 0.70})


def test_completion_and_n_close():
    from humanoid_rl.stage2.select import TOL, completion, n_close
    assert TOL == 0.15
    r = res({"walk": 0.62, "turn": 0.77, "squat": 0.50})          # kick missing
    assert completion(r) == {"walk": 0.62, "turn": 0.77, "squat": 0.50}
    # walk 0.62 >= 0.77-0.15 (boundary, float-safe); turn 0.77 < 0.78; squat no; kick missing -> 1
    assert n_close(r, STEP0) == 1


def test_rank_order_is_lexicographic():
    from humanoid_rl.stage2.select import rank
    full = {"walk": 0.9, "turn": 0.9, "squat": 0.9, "kick": 0.9}
    three = {"walk": 0.9, "turn": 0.9, "squat": 0.9, "kick": 0.1}
    cands = {
        "a_three_categories": (20e6, res(three, falls=0, drift=0.01, jrms=0.01, kp=0.01)),   # (1) loses despite the rest
        "b_one_fall": (60e6, res(full, falls=1, drift=0.05)),
        "c_drift_high": (100e6, res(full, falls=0, drift=0.40, jrms=0.10)),
        "d_drift_low": (150e6, res(full, falls=0, drift=0.20, jrms=0.30)),                   # (2) drift beats (3)
    }
    assert rank(cands, STEP0) == ["d_drift_low", "c_drift_high", "b_one_fall", "a_three_categories"]


def test_tie_breaks_joint_keypoint_then_fewer_steps():
    from humanoid_rl.stage2.select import rank
    full = {"walk": 0.9, "turn": 0.9, "squat": 0.9, "kick": 0.9}
    cands = {"late": (200e6, res(full, jrms=0.17, kp=0.06)), "early": (60e6, res(full, jrms=0.17, kp=0.06)),
             "kp_worse": (20e6, res(full, jrms=0.17, kp=0.08)), "jrms_better": (100e6, res(full, jrms=0.16, kp=0.09))}
    assert rank(cands, STEP0) == ["jrms_better", "early", "late", "kp_worse"]


def test_root_drift_speed_caps_verdict_never_rank():
    from humanoid_rl.stage2.select import rank
    full = {"walk": 0.9, "turn": 0.9, "squat": 0.9, "kick": 0.9}
    x, y = res(full, jrms=0.17), res(full, jrms=0.18)
    y["checks"]["root_drift_per_10s"]["value"] = 0.0
    y["checks"]["speed_caps"]["value"] = 0.0
    y["verdict"] = "DEV PASS"
    assert rank({"x": (1, x), "y": (1, y)}, STEP0) == ["x", "y"]


def test_step0_is_not_a_candidate():
    from humanoid_rl.stage2.select import rank
    with pytest.raises(ValueError):
        rank({"step0": (0, STEP0)}, STEP0)
