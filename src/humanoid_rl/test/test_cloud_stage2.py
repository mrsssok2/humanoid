"""scripts/cloud_run_stage2.sh (committed 2026-12-01 BEFORE the script; user: ONE Vast rental, setup paid once).

Spec, in order, every stage RESUMABLE (re-run the same command: finished stages are skipped):
  0. pre-flight (seconds): --warm (the uploaded v4a_warm.tar.gz, extracted safely, or a run folder) has a DONE of
     --base-variant and its judged checkpoint; the step-0 stage-2 policy is exported (rl_train_stage2 --export-warm-start).
  1. banks: build_motion_bank --split train and --split dev (CMU clips fetched once into BASE/cmu).
  2. step-0 DEV sanity: rl_eval_stage2 --set dev on the step-0 policy (expected: no over-speed frames).
  3. smoke run (rl_train_stage2 --smoke) + a PARTIAL DEV eval of it.
     STOP 1: "Continue to the speed test? [y/N]" (N: stops, DESTROY reminder).
  4. speed test -> rl_estimate -> cloud_cost (projected cost vs the shared Rs 1000 cap minus --spent-inr; over the cap
     the script stops). STOP 2: "Start the full run? [y/N]".
  5. full run (resumable) + full DEV eval; never held-out (no flag); results tarball (no banks, no CMU files);
     DESTROY reminder.
  --cpu-dry-run: the same stages on CPU with toy sizes (local CMU clips, no fetch, --cpu-tiny, eval subsets), for
     this test; answers come from stdin.
The dry run is slow (several JAX compiles on CPU, ~15-30 min): it runs only with RUN_CLOUD_DRY=1, under the lock,
CPU only, nice 19:
  RUN_CLOUD_DRY=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= nice -n 19 .venv-train/bin/python -m pytest \
      -o addopts=--import-mode=importlib -q -p no:cacheprovider src/humanoid_rl/test/test_cloud_stage2.py
"""
from __future__ import annotations

import json
import os
import subprocess
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/cloud_run_stage2.sh"
RUN = ROOT / "rl_runs/review/sweep_v4a_v4b_v4c_20261201T071853/sweep_v4a_v4b_v4c/full_v4a"


def test_script_has_both_stop_points_and_no_heldout():
    s = SCRIPT.read_text()
    assert s.startswith("#!/usr/bin/env bash") and "set -uo pipefail" in s
    assert 'read -r -p "Continue to the speed test? [y/N] "' in s
    assert 'read -r -p "Start the full run? [y/N] "' in s
    assert s.index("Continue to the speed test") < s.index("cloud_cost.py") < s.index("Start the full run")
    assert "--heldout" not in s and "--set heldout" not in s and "eval_heldout" not in s
    for k in ("--split train", "--split dev", "--export-warm-start", "--base-variant", "--spent-inr", "--set dev",
              "rl_estimate.py", "DESTROY"):
        assert k in s, k
    assert "--yes" not in s                                     # the two stops always ask
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0


def _dry(base, answers, warm):
    env = dict(os.environ, BASE=str(base), WORK=str(ROOT), VENV=str(ROOT / ".venv-train"), JAX_PLATFORMS="cpu",
               CUDA_VISIBLE_DEVICES="")
    return subprocess.run(["bash", str(SCRIPT), "--cpu-dry-run", "--price-per-h", "0.4", "--currency", "USD",
                           "--warm", str(warm), "--base-variant", "v4a"],
                          input=answers, capture_output=True, text=True, env=env, timeout=5400)


@pytest.mark.skipif(os.environ.get("RUN_CLOUD_DRY") != "1", reason="slow CPU dry run: RUN_CLOUD_DRY=1 (under the lock)")
def test_cpu_dry_run_stops_and_resumes(tmp_path):
    pytest.importorskip("jax")
    if not (RUN / "DONE").exists():
        pytest.skip("local v4a run not present")
    warm = tmp_path / "v4a_warm.tar.gz"
    with tarfile.open(warm, "w:gz") as t:
        for rel in ("DONE", "s000/000006389760", "export/policy.json"):
            t.add(RUN / rel, arcname=f"full_v4a/{rel}")
    base = tmp_path / "box"
    r = _dry(base, "y\nn\n", warm)                              # stop 1: yes; stop 2: no
    out = r.stdout + r.stderr
    assert r.returncode == 0, out[-4000:]
    S = base / "runs/stage2_v4a"
    for f in ("banks/train.npz", "banks/dev.npz", "step0/WARM_EXPORT", "step0/eval_dev/result.json", "smoke/DONE",
              "smoke/eval_dev_partial/result.json", "speedtest/estimate.json", "speedtest/cost.txt"):
        assert (S / f).exists(), f
    assert json.loads((S / "step0/eval_dev/result.json").read_text())["verdict"].startswith("DEV ")
    assert not (S / "full").exists() and "DESTROY" in out
    r = _dry(base, "y\n", warm)                                 # resume: only stop 2 is asked again
    out = r.stdout + r.stderr
    assert r.returncode == 0, out[-4000:]
    assert out.count("Continue to the speed test?") == 0 and "Start the full run?" in out
    assert (S / "full/DONE").exists() and (S / "full/eval_dev/result.json").exists()
    assert json.loads((S / "full/export/policy.json").read_text())["meta"]["base_variant"] == "v4a"
    tb = base / "runs/stage2_v4a.tar.gz"
    with tarfile.open(tb) as t:
        names = t.getnames()
    assert any(n.endswith("full/eval_dev/result.json") for n in names)
    assert not any("/banks/" in n and n.endswith(".npz") for n in names) and not any(n.endswith(".bvh") for n in names)
    assert not any("heldout" in n for n in names)
