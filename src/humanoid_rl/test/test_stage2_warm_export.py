"""Stage-2 'step 0' export (committed 2026-12-01 BEFORE the code; plan section 22): the zero-policy DEV sanity check
runs the stage-2 policy as it is at step 0 - the stage-1 legs under the kinematic copy of the reference (upper-body
residual 0) - so the DEV evaluator measures what the reference + stage-1 legs do before any stage-2 training
(expected: no over-speed frames after the ramp-in fix).

Spec: rl_train_stage2.py --export-warm-start (default off): builds the warm-start params exactly as training would
(check_base_variant, warm_start_checkpoint, surgery), exports them to CKPT/export/policy.json (meta.base_variant,
meta.step0 = true), writes CKPT/WARM_EXPORT (never DONE: it is not a trained run), trains nothing; --bank not needed.
Property checked against the stage-1 export of the SAME checkpoint (full_v4a/export/policy.json, exported from
000006389760): leg outputs identical on the stage-1 inputs, zero on the new inputs; upper-body outputs all zero;
normaliser of the stage-1 inputs identical.
Skipped without jax / the local v4a run (rl_runs/, git-ignored). CPU only:
  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= nice -n 19 .venv-train/bin/python -m pytest -o addopts=--import-mode=importlib \
      -q -p no:cacheprovider src/humanoid_rl/test/test_stage2_warm_export.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "rl_runs/review/sweep_v4a_v4b_v4c_20261201T071853/sweep_v4a_v4b_v4c/full_v4a"


def test_export_warm_start_flag_is_default_off():
    src = (ROOT / "scripts/rl_train_stage2.py").read_text()
    assert '"--export-warm-start", action="store_true"' in src
    assert "if a.export_warm_start" in src


def test_step0_export_matches_stage1(tmp_path):
    pytest.importorskip("jax")
    pytest.importorskip("brax")
    if not (RUN / "DONE").exists() or not (RUN / "export/policy.json").exists():
        pytest.skip("local v4a run not present")
    out = tmp_path / "ws"
    env = dict(os.environ, JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/rl_train_stage2.py"), "--ckpt-dir", str(out),
                        "--warm-start", str(RUN), "--base-variant", "v4a", "--export-warm-start"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert (out / "WARM_EXPORT").exists() and not (out / "DONE").exists()
    p = json.loads((out / "export/policy.json").read_text())
    s1 = json.loads((RUN / "export/policy.json").read_text())
    assert p["meta"]["base_variant"] == "v4a" and p["meta"]["step0"] is True
    n1 = len(s1["obs_mean"])
    W, B = [np.asarray(w) for w in p["weights"]], [np.asarray(b) for b in p["biases"]]
    W1, B1 = [np.asarray(w) for w in s1["weights"]], [np.asarray(b) for b in s1["biases"]]
    assert B[-1].shape == (29,) and B1[-1].shape == (12,)
    assert W[0].shape[0] == n1 + 109
    assert np.allclose(W[0][:n1], W1[0], atol=1e-6) and np.all(W[0][n1:] == 0)   # new inputs: zero rows
    for k in range(1, len(W) - 1):
        assert np.allclose(W[k], W1[k], atol=1e-6) and np.allclose(B[k], B1[k], atol=1e-6)
    assert np.allclose(W[-1][:, :12], W1[-1], atol=1e-6) and np.allclose(B[-1][:12], B1[-1], atol=1e-6)
    assert np.all(W[-1][:, 12:] == 0) and np.all(B[-1][12:] == 0)                  # upper residual = 0
    assert np.allclose(p["obs_mean"][:n1], s1["obs_mean"], atol=1e-6)
    assert np.allclose(p["obs_std"][:n1], s1["obs_std"], atol=1e-6)
