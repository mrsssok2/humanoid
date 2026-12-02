#!/usr/bin/env python3
"""Record the landmark stream (/humanoid/human_pose, every HumanPose field) of a webcam dry run to OUT.jsonl, one line
per message (humanoid_teleop.bridge.pose_log.pose_row). Flag rl_dryrun_record_landmarks (default off; the dry run sets
it in its own flags copy with LANDMARKS=1). BODY DATA: OUT must be under the git-ignored rl_runs/; never commit it.
  python3 scripts/record_human_pose.py rl_runs/live/webcam/<stamp>/human_pose.jsonl"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_teleop", "humanoid_common")]

from humanoid_common.flags import enabled  # noqa: E402
from humanoid_teleop.bridge.pose_log import out_path_ok, pose_row  # noqa: E402


def main():
    out = Path(sys.argv[1])
    if not enabled("rl_dryrun_record_landmarks"):
        print("rl_dryrun_record_landmarks is off: not recording", flush=True)
        return 0
    if not out_path_ok(out):
        print(f"refusing {out}: body data goes only under the git-ignored rl_runs/", flush=True)
        return 2
    import rclpy
    from rclpy.node import Node

    from humanoid_interfaces.msg import HumanPose

    rclpy.init()
    node = Node("record_human_pose")
    out.parent.mkdir(parents=True, exist_ok=True)
    f = open(out, "a", buffering=1)
    n = [0]

    def cb(m):
        f.write(json.dumps(pose_row(m, time.time())) + "\n")
        n[0] += 1

    node.create_subscription(HumanPose, "/humanoid/human_pose", cb, 100)
    print(f"recording /humanoid/human_pose -> {out}", flush=True)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, Exception):  # noqa: BLE001  (shutdown at the end of the run)
        pass
    f.close()
    print(f"recorded {n[0]} messages", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
