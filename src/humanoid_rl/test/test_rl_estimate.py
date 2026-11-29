"""Throughput estimator (unit tests, with the code): the compile interval is excluded; cost and budget arithmetic."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("rl_estimate", Path(__file__).resolve().parents[3] / "scripts/rl_estimate.py")
est = importlib.util.module_from_spec(spec)
spec.loader.exec_module(est)


def test_throughput_excludes_compile():
    rows = [{"step": 0, "wall_s": 0}, {"step": 1_000_000, "wall_s": 300}, {"step": 3_000_000, "wall_s": 400},
            {"step": 5_000_000, "wall_s": 500}]
    rate, comp = est.throughput(rows)
    assert rate == pytest.approx(20_000) and comp == 300


def test_needs_three_rows():
    with pytest.raises(ValueError):
        est.throughput([{"step": 0, "wall_s": 0}, {"step": 1, "wall_s": 1}])


def test_estimate_cost_and_cap_in_rupees():
    e = est.estimate(20_000, 300, 200e6, inr_per_h=100.0, cap_inr=1000, overhead_s=600)
    assert e["gpu_hours"] == pytest.approx((10_000 + 900) / 3600)
    assert e["inr"] == pytest.approx(e["gpu_hours"] * 100) and e["fits_cap"] and e["runs_in_cap"] == 3
    assert not est.estimate(200, 0, 200e6, inr_per_h=100.0, cap_inr=1000)["fits_cap"]


def test_size_for_hours():
    r = est.size_for_hours(20_000, 300, 4.0, inr_per_h=100.0, overhead_s=600)
    assert r["steps"] == pytest.approx((4 * 3600 - 900) * 20_000) and r["inr"] == pytest.approx(400.0)
    assert est.size_for_hours(20_000, 300, 0.1)["steps"] == 0.0
