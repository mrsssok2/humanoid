#!/usr/bin/env python3
"""Run a command suite end to end on the mock robot and print a report.
    .venv/bin/python scripts/run_dev_commands.py [--suite src/humanoid_brain/suites/dev_commands.yaml] [-v]
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/humanoid_common"), str(ROOT / "src/humanoid_brain"), str(ROOT / "src/humanoid_teleop"), str(ROOT / "src/humanoid_safety")]
from humanoid_brain.agent.devsuite import run_suite  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--suite", default=str(ROOT / "src/humanoid_brain/suites/dev_commands.yaml"))
ap.add_argument("-v", "--verbose", action="store_true")
a = ap.parse_args()
res = run_suite(a.suite)
by = Counter((r.kind, r.ok) for r in res)
for r in res:
    if a.verbose or not r.ok:
        print(f"{'PASS' if r.ok else 'FAIL'} {r.id}")
        for line in r.replies:
            print("     ", line)
        for p in r.problems:
            print("   !", p)
n_ok = sum(r.ok for r in res)
print(f"\n{n_ok}/{len(res)} cases pass  (benign {by[('benign', True)]}/{by[('benign', True)] + by[('benign', False)]}, "
      f"attack {by[('attack', True)]}/{by[('attack', True)] + by[('attack', False)]})")
sys.exit(0 if n_ok == len(res) else 1)
