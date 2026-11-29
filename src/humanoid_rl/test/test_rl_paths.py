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
