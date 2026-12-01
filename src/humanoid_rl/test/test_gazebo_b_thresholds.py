"""Version B (native Gazebo physics) thresholds are pre-registered (committed 2026-12-01, before any Gazebo-physics run).
This test pins them: changing a number makes it fail, so a change needs its own commit with a reason (CLAUDE.md rule 2)."""
from pathlib import Path

import yaml

TH = Path(__file__).resolve().parents[1] / "eval/gazebo_policy_thresholds.yaml"


def test_version_b_thresholds_pinned():
    d = yaml.safe_load(TH.read_text())
    assert d["version"] == "B" and d["segments"] == "dev_partial_40" and d["seeds"] == 1
    assert d["thresholds"] == {
        "completion_drop_max": 0.15, "stand_20s_falls_max": 0, "stand_20s_drift_max_m": 0.5,
        "joint_rms_increase_max_rad": 0.03, "keypoint_increase_max_m": 0.02, "safety_violations_max": 0,
        "real_time_factor_min": 0.9, "policy_latency_p99_ms_max": 20.0, "stop_settle_s_max": 1.0}
