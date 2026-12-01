"""Parallel CMU bank build (committed 2026-12-01 BEFORE the code): the first Vast run fetched + retargeted ~8 clips/min
in ONE process, mostly waiting on the network (~85 min for 701 clips).

Spec (scripts/build_motion_bank.py):
  fetch_all(cids, cmu_dir, jobs, download=None) -> {cid: error} for the clips that could not be fetched.
      Threads (network-bound); a clip already in cmu_dir is never downloaded again; a download goes to <cid>.bvh.part
      and is renamed only when complete, so a failed / interrupted download never leaves a .bvh (or a .part) behind.
      download(url, dest) defaults to urllib.request.urlretrieve.
  retarget_all(paths, jobs) -> [(clip or None, error or None)] in the SAME order as paths (processes; jobs=1 = in
      process): the bank is identical whatever --jobs is.
  --jobs N (default 8). With --max-per-category the first N clips of each category (motion-set order) are selected
      BEFORE fetching; a clip that fails is reported missing, not replaced.
  scripts/cloud_run_stage2.sh passes --jobs to both bank builds.
"""
from __future__ import annotations

import importlib.util
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
CMU = ROOT / "data/mocap/cmu"


def _load():
    spec = importlib.util.spec_from_file_location("build_motion_bank", ROOT / "scripts/build_motion_bank.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_fetch_all_is_parallel_skips_existing_and_never_leaves_partials(tmp_path):
    b = _load()
    calls, lock = [], threading.Lock()

    def slow(url, dest):
        with lock:
            calls.append(url)
        time.sleep(0.2)
        if "02_13" in url:                                   # fails half-way: a partial file exists, then an error
            Path(dest).write_text("partial")
            raise OSError("connection reset")
        Path(dest).write_text("HIERARCHY")

    cids = [f"02_{i:02d}" for i in range(1, 17)]
    (tmp_path / "02_01.bvh").write_text("HIERARCHY")         # already cached
    t0 = time.time()
    missing = b.fetch_all(cids, tmp_path, jobs=8, download=slow)
    assert time.time() - t0 < 1.5                             # 15 downloads x 0.2 s sequential = 3 s
    assert len(calls) == 15 and not any("02_01.bvh" in u for u in calls)
    assert set(missing) == {"02_13"} and "reset" in missing["02_13"]
    assert not (tmp_path / "02_13.bvh").exists() and not list(tmp_path.glob("*.part"))
    assert all((tmp_path / f"{c}.bvh").exists() for c in cids if c != "02_13")
    calls.clear()
    again = b.fetch_all(cids, tmp_path, jobs=8, download=slow)   # second pass: only the failed clip is tried again
    assert set(again) == {"02_13"} and len(calls) == 1 and "02_13" in calls[0]


def test_retarget_all_keeps_order_and_matches_sequential():
    b = _load()
    paths = sorted(CMU.glob("*.bvh"))[:3] if CMU.exists() else []
    if len(paths) < 2:
        pytest.skip("no local CMU clips (data/mocap/cmu, git-ignored)")
    paths = paths + [CMU / "does_not_exist.bvh"]
    seq = b.retarget_all(paths, jobs=1)
    par = b.retarget_all(paths, jobs=2)
    assert len(seq) == len(par) == len(paths)
    assert seq[-1][0] is None and seq[-1][1] and par[-1][0] is None and par[-1][1]
    for (c1, e1), (c2, e2) in zip(seq[:-1], par[:-1]):
        assert e1 is None and e2 is None
        assert c1.joint_names == c2.joint_names and np.array_equal(c1.positions, c2.positions)
        assert np.array_equal(c1.times, c2.times)


def test_jobs_flag_and_cloud_script():
    src = (ROOT / "scripts/build_motion_bank.py").read_text()
    assert '"--jobs", type=int, default=8' in src
    assert "fetch_all(" in src and "retarget_all(" in src
    cloud = (ROOT / "scripts/cloud_run_stage2.sh").read_text()
    assert "--jobs" in cloud
