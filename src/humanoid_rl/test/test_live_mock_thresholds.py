"""Pins the version-A mock-session / display-check thresholds (pre-registered 2026-12-02, before any run). Changing a
number here is a threshold change: only with the user's decision, never to make a run pass (CLAUDE.md rule 2)."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]


def test_thresholds_pinned():
    t = yaml.safe_load((ROOT / "src/humanoid_rl/eval/live_mock_thresholds.yaml").read_text())
    assert t["version"] == "A" and t["segments"] == "dev_partial_40" and t["seeds"] == 1
    assert "p021M" in t["policy"]
    assert t["mock_session"] == {"completion_drop_max": 0.15, "stand_20s_falls_max": 0, "stand_20s_drift_max_m": 0.5,
                                 "safety_violations_max": 0, "track_after_stop_max": 0, "stop_falls_max": 0,
                                 "stop_settle_s_max": 1.0, "policy_latency_p99_ms_max": 20.0,
                                 "stop_settle_still_qd_max_rad_s": 0.05,
                                 "stop_settle_reference": "policy_stand_pose_dev_stand_20s_last_1s"}
    assert t["display_check"] == {"caption_published": True, "display_joint_err_p95_rad_max": 0.05,
                                  "display_base_err_p95_m_max": 0.03, "neck_violations_max": 0,
                                  "real_time_factor_min": 0.9}
