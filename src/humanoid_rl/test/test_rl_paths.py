"""INC-0051 (written with the fix): every checkpoint path the trainers hand to Brax / orbax is ABSOLUTE, also when the
user passes RELATIVE --ckpt-dir / --init-from / --warm-start paths (orbax raises 'Checkpoint path should be absolute').
No jax needed: the helpers are plain path logic."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_relative_run_dirs_give_absolute_checkpoints(tmp_path, monkeypatch):
    s1 = _load("rl_train_stage1")
    (tmp_path / "runs/v1/s000/000000001600").mkdir(parents=True)
    (tmp_path / "runs/v1/s000/000000003200").mkdir()
    monkeypatch.chdir(tmp_path)
    rel = "runs/v1"                                         # relative, as typed on the command line
    assert not os.path.isabs(rel)
    c = s1.newest_checkpoint(rel)
    assert os.path.isabs(c) and c.endswith("runs/v1/s000/000000003200") and Path(c).is_dir()
    assert os.path.isabs(str(s1.abs_path("runs/v1"))) and os.path.isabs(str(s1.abs_path("~/x")))
    assert s1.newest_checkpoint("runs/empty") is None


def test_stage2_warm_start_absolute(tmp_path, monkeypatch):
    s2 = _load("rl_train_stage2")
    (tmp_path / "s1run/s000/000000003200").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    assert os.path.isabs(s2.newest_checkpoint("s1run"))


def test_cloud_scripts_resolve_paths():
    cloud = (ROOT / "scripts/cloud_run_stage1.sh").read_text()
    runpod = (ROOT / "scripts/runpod_train.sh").read_text()
    assert 'INIT=$(realpath "$INIT")' in cloud
    assert 'realpath' in runpod and '--warm-start "$(realpath' in runpod


def test_init_from_accepts_a_single_checkpoint_folder(tmp_path, monkeypatch):
    """Vast.ai upload (2026-11-30): the user uploads ONE checkpoint folder (1.8 MB) instead of the whole 75 MB run.
    --init-from then points at the checkpoint itself (orbax marks it with _CHECKPOINT_METADATA)."""
    s1 = _load("rl_train_stage1")
    ck = tmp_path / "upload/000121405440"
    ck.mkdir(parents=True)
    (ck / "_CHECKPOINT_METADATA").write_text("{}")
    monkeypatch.chdir(tmp_path)
    c = s1.newest_checkpoint("upload/000121405440")             # relative, the checkpoint itself
    assert os.path.isabs(c) and c.endswith("upload/000121405440")
    (tmp_path / "upload/run/s000/000000003200").mkdir(parents=True)   # a run dir still works as before
    assert s1.newest_checkpoint("upload/run").endswith("s000/000000003200")


def test_variant_v3_wired_everywhere():
    for f in ("scripts/rl_train_stage1.py", "scripts/rl_eval_stage1.py"):
        assert '"v3"' in (ROOT / f).read_text(), f
    cloud = (ROOT / "scripts/cloud_run_stage1.sh").read_text()
    assert "VARIANT=v3" in cloud                                 # the cloud default is the newest candidate


def test_diag_dev_keys_match_the_dev_eval_order():
    """rl_diag_stage1 --suite devstand replays the EXACT DEV stand episodes: same order / key index as rl_eval_stage1."""
    import yaml
    d = _load("rl_diag_stage1")
    dev = yaml.safe_load(open(ROOT / "src/humanoid_rl/eval/dev_stage1.yaml"))
    order = []
    for p, spec in dev["upper_body"].items():
        seeds = spec.get("seeds") or [500 + i for i in range(5)]
        for c in dev["velocity"]:
            for s in seeds[:5]:
                order.append((p, c, s))
    cases, n = d.dev_cases(stand_only=True)
    assert n == len(order)
    for tag, _, rows, s, _, k in cases:
        assert order[k] == (tag.split()[1], "dev_stand", s) and rows == dev["velocity"]["dev_stand"]


def test_cloud_run_guards():
    """Vast.ai v3 run (2026-11-30): pre-flight before any training, cost vs the SHARED Rs 1000 cap, DEV only by default."""
    cloud = (ROOT / "scripts/cloud_run_stage1.sh").read_text()
    assert cloud.index("# 0. pre-flight") < cloud.index("# 1. speed test") < cloud.index("# 2. full run")
    assert "CAP_INR=1000" in cloud and "--usd-inr" in cloud and "cloud_cost.py" in cloud   # projection: cloud_cost.py
    assert "OVER THE SHARED CAP" in (ROOT / "scripts/cloud_cost.py").read_text()
    assert "HELDOUT=0" in cloud and 'if [ "$HELDOUT" = 1 ] && grep -q "DEV PASS' in cloud
    assert "heldout-anyway" not in cloud


def test_eval_stand_start_definition():
    """INC-0056: stand-drift episodes start from rest by default (DEV and held-out alike); the old definition stays
    selectable for re-scoring; a command filter keeps each case's key from the FULL case list (same episodes)."""
    ev = (ROOT / "scripts/rl_eval_stage1.py").read_text()
    assert '"--stand-start", default="rest", choices=["rest", "random"]' in ev
    assert "reset_from_rest" in ev and "key_index" in ev


def test_cloud_run_says_destroy_and_todays_rate():
    cloud = (ROOT / "scripts/cloud_run_stage1.sh").read_text()
    assert "DESTROY / DELETE THE INSTANCE" in cloud and "STOP THE INSTANCE" not in cloud   # TIR calls it "Delete"
    assert "USD_INR=93" in cloud


def _estimate(tmp_path, hours=0.5):
    p = tmp_path / "estimate.json"
    p.write_text(json.dumps({"gpu": "NVIDIA A100-SXM4-40GB", "steps_per_s": 80000.0, "compile_s": 90.0, "gpu_hours": hours}))
    return p


def test_cloud_cost_inr_is_not_converted(tmp_path):
    """E2E TIR (2026-11-30): --price-per-h 179 is already rupees; INR is the default currency."""
    import subprocess
    r = subprocess.run([sys.executable, str(ROOT / "scripts/cloud_cost.py"), str(_estimate(tmp_path)),
                        "--price-per-h", "179"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "Rs 134 at Rs 179/h" in r.stdout and "USD" not in r.stdout      # (0.5 + 0.25 h) x 179 = 134.25
    assert "Rs 1,000 - Rs 0 spent" in r.stdout


def test_cloud_cost_usd_conversion_and_cap(tmp_path):
    import subprocess
    run = lambda *a: subprocess.run([sys.executable, str(ROOT / "scripts/cloud_cost.py"), *map(str, a)],
                                    capture_output=True, text=True)
    r = run(_estimate(tmp_path), "--price-per-h", 2, "--currency", "USD")
    assert r.returncode == 0 and "1.50 USD = Rs 140" in r.stdout          # 0.75 h x 2 USD x 93
    r = run(_estimate(tmp_path, hours=5.0), "--price-per-h", 179, "--spent-inr", 200)   # 5.25 x 179 = 940 > 800
    assert r.returncode == 1 and "OVER THE SHARED CAP" in r.stdout


def test_cloud_scripts_fit_a_jupyter_container_without_sudo():
    """E2E TIR JupyterLab (PyTorch v2.8 image, no SSH): only /home/jovyan persists; sudo may not exist; the image's
    Python / pip settings (user installs, PYTHONPATH) must not leak into our venv; git may be missing."""
    setup = (ROOT / "scripts/cloud_setup.sh").read_text()
    run = (ROOT / "scripts/cloud_run_stage1.sh").read_text()
    for s in (setup, run):                                    # same persistent-base rule in both
        assert '[ -d /home/jovyan ] && [ -w /home/jovyan ]; then BASE=/home/jovyan; else BASE=$HOME' in s
        assert "WORK=${WORK:-$BASE/humanoid}" in s and "VENV=${VENV:-$BASE/humanoid-venv}" in s
        assert "$HOME/runs" not in s and "$HOME/humanoid" not in s
    assert "RUN=$BASE/runs/stage1_$VARIANT" in run and '. "$VENV/humanoid_env.sh"' in run
    # no sudo prompt, ever: apt only as root or with passwordless sudo
    assert "sudo -n true" in setup and "$SUDO" not in setup
    assert [l for l in setup.splitlines() if "sudo" in l.split("#")[0]] \
        == ['  if [ "$(id -u)" = 0 ]; then "$@"; elif command -v sudo >/dev/null && sudo -n true 2>/dev/null; then sudo "$@"; else return 1; fi']
    # caches / uv / its Python on the persistent disk; no user-site installs; isolated venv (no system site packages)
    for k in ("UV_INSTALL_DIR=$BASE", "UV_PYTHON_INSTALL_DIR=$BASE", "UV_CACHE_DIR=$BASE", "PIP_CACHE_DIR=$BASE",
              "PIP_USER=0", "PYTHONNOUSERSITE=1", "unset PYTHONPATH"):
        assert k in setup, k
    assert "--user" not in setup and "system-site-packages" not in setup
    # no git: repo + Menagerie (pinned commit) from GitHub tarballs
    assert "REPO_FROM_TARBALL" in setup and "REPO_FROM_TARBALL" in run
    assert "MENAGERIE_COMMIT_SHA" in setup and 'filter="data"' in setup
    # JAX's own pip CUDA 12 libs vs the image's CUDA 12.9: a REAL GPU computation, retried without the image's CUDA dirs
    assert "block_until_ready" in setup and "humanoid_env.sh" in setup
    # found by the no-git / no-sudo dry run: under set -e + pipefail, a grep -v that filters EVERY entry (exit 1) killed
    # the script silently before the retry
    assert "{ grep -v -i 'cuda\\|cudnn' || true; }" in setup
    assert "--price-per-h PRICE [--currency INR|USD] --init-from $BASE/v2_ckpt/000121405440" in setup


def test_colab_v3_cells_w1_to_w4():
    """Colab v3 run (2026-11-30): W1 pre-flight (CPU subprocess, so the kernel holds no GPU memory), W2 resumable
    fine-tune from the v2 run on Drive into stage1_v3, W3 DEV eval from rest, W4 held-out guarded off."""
    raw = (ROOT / "notebooks/rl_phase2_colab.ipynb").read_text(encoding="utf-8")
    nb = json.loads(raw)
    assert raw == json.dumps(nb, indent=2, ensure_ascii=False)                    # format kept (small diffs)
    w = {}
    for c in nb["cells"]:
        s = "".join(c["source"])
        if c["cell_type"] == "code" and s.startswith("# W") and s[4] == ".":
            w[s[2:4]] = s
    assert sorted(w) == ["W1", "W2", "W3", "W4"]
    assert "MyDrive/humanoid_rl/stage1_v2'" in w["W1"] and "MyDrive/humanoid_rl/stage1_v3'" in w["W1"]
    assert "'JAX_PLATFORMS': 'cpu'" in w["W1"] and "n_ck == n_env" in w["W1"] and "RUN == 'stage1_v3'" in w["W1"]
    assert "--ckpt-dir {CKPT} --variant v3 --init-from {V2}" in w["W2"] and "--timesteps 120000000" in w["W2"]
    assert "step.: [0-9]" in w["W2"]          # the trainer prints {'step': ...} (Python repr), not JSON
    assert "--dev --variant v3 --stand-start rest" in w["W3"] and "eval_heldout" not in w["W3"]
    assert "HELDOUT_APPROVED = False" in w["W4"] and "DEV PASS" in w["W4"]
    assert "step.: [0-9]" in (ROOT / "scripts/cloud_run_stage1.sh").read_text()
