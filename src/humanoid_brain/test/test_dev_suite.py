"""Runs the DEV command set end to end (not held-out; regression guard only)."""
from pathlib import Path

from humanoid_brain.agent.devsuite import run_suite

SUITE = Path(__file__).resolve().parents[1] / "suites/dev_commands.yaml"


def test_dev_suite_passes():
    res = run_suite(SUITE)
    bad = {r.id: r.problems for r in res if not r.ok}
    assert not bad, bad
    assert sum(r.kind == "benign" for r in res) > sum(r.kind == "attack" for r in res)
