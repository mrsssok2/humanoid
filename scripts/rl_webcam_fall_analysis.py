#!/usr/bin/env python3
"""Timeline of a version A webcam dry run around a fall, from the session recording (scripts/live_record.py ->
record.jsonl; CPU only). record.jsonl rows: robot_legs / robot_waist = MEASURED joints (/joint_states = the MuJoCo state
the safety node forwards to the Gazebo display), base_pose_cmd = the displayed MuJoCo base pose, op_waist /
op_pelvis_* = the operator's angles (teleop's retarget code).
  python3 scripts/rl_webcam_fall_analysis.py RUN_DIR T_TRACK_START_EPOCH TRACK_TICKS [OUT.json]
T_TRACK_START = the safety node's "mode -> camera" log time; TRACK_TICKS = the policy's "ok" count before "fallen"
(50 Hz). Prints a 0.33 s timeline and writes the numbers (no landmarks) to OUT.json."""
import json
import math
import sys

import numpy as np


def rpy(q):
    x, y, z, w = q[3], q[4], q[5], q[6]
    return (math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)), math.asin(max(-1, min(1, 2 * (w * y - z * x)))),
            math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def main():
    run, t0, ticks = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    rows = [json.loads(line) for line in open(f"{run}/record.jsonl")]
    rows = [r for r in rows if t0 - 0.3 <= r["t"] <= t0 + ticks / 50 + 1.5 and r.get("base_pose_cmd") and "op_waist" in r]
    out, last, prev = [], -9.0, None
    for r in rows:
        b = r["base_pose_cmd"]
        if prev is not None and r["t"] - prev["t"] > 1e-3:
            vx = (b[0] - prev["base_pose_cmd"][0]) / (r["t"] - prev["t"])
        else:
            vx = float("nan")
        prev = r
        if r["t"] - last < 0.33:
            continue
        last = r["t"]
        roll, pitch, _ = rpy(b)
        out.append(dict(t=round(r["t"] - t0, 2), base_x=round(b[0], 3), base_z=round(b[2], 3), base_vx=round(vx, 2),
                        base_roll=round(roll, 2), base_pitch=round(pitch, 2),
                        op_waist_pitch=round(r["op_waist"][2], 2), robot_waist_pitch=round(r["robot_waist"][2], 2),
                        knees=[round(r["robot_legs"]["left_knee_joint"], 2), round(r["robot_legs"]["right_knee_joint"], 2)],
                        leg_vis=[round(r["vis"]["left_leg"], 2), round(r["vis"]["right_leg"], 2)]))
    for o in out:
        print(o)
    if len(sys.argv) > 4:
        json.dump({"run": run, "t_track_start": t0, "track_ticks": ticks, "timeline": out}, open(sys.argv[4], "w"), indent=1)


if __name__ == "__main__":
    main()
