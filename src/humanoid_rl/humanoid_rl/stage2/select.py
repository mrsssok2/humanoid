"""Stage-2 checkpoint selection on the full DEV set (plan section 25; rule and tests committed before any eval).
Lexicographic: (1) most completion categories within TOL of step 0, (2) stand_20s falls then drift, (3) joint_rms then
keypoint_mpjpe, ties -> fewer training steps. Root drift, speed_caps and the verdict never rank."""
from __future__ import annotations

TOL = 0.15
_EPS = 1e-9                                  # float-safe boundary: 0.62 >= 0.77 - 0.15 counts


def completion(result):
    return {k[len("completion_"):]: float(v["value"]) for k, v in result["checks"].items() if k.startswith("completion_")}


def n_close(result, step0, tol=TOL):
    got, ref = completion(result), completion(step0)
    return sum(1 for c, r in ref.items() if c in got and got[c] >= r - tol - _EPS)


def key(result, step0, steps, tol=TOL):
    ch = result["checks"]
    stand = ch["stand_20s"]["value"]
    return (-n_close(result, step0, tol), int(stand["falls"]), float(stand["drift_m"]),
            float(ch["joint_rms"]["value"]), float(ch["keypoint_mpjpe"]["value"]), float(steps))


def rank(cands, step0, tol=TOL):
    for name, (steps, _) in cands.items():
        if name == "step0" or steps == 0:
            raise ValueError(f"{name}: step 0 is the reference, not a candidate")
    return sorted(cands, key=lambda n: key(cands[n][1], step0, cands[n][0], tol))
