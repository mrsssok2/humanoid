"""INC-0051 (written with the fix): every checkpoint path the trainers hand to Brax / orbax is ABSOLUTE, also when the
user passes RELATIVE --ckpt-dir / --init-from / --warm-start paths (orbax raises 'Checkpoint path should be absolute').
No jax needed: the helpers are plain path logic."""
from __future__ import annotations

import importlib.util
import os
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
    assert "CAP_INR=1000" in cloud and "OVER THE SHARED CAP" in cloud and "--usd-inr" in cloud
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
    assert "DESTROY THE INSTANCE" in cloud and "STOP THE INSTANCE" not in cloud
    assert "USD_INR=93" in cloud
