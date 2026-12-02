"""Cloud pre-flight must catch a box whose GPU cannot run the physics (tests committed 2026-12-02 BEFORE the code).
Box report (v7 run, first Vast box): CUDA driver 12.7, Warp needs >= 13.0; every physics call failed with IndexError,
but the pre-flight said OK (it only loaded the checkpoint and read the observation size at reset).
Spec scripts/cloud_preflight.py (pure parts importable without jax):
  parse_cuda_version(nvidia_smi_text) -> (major, minor) | None   ("CUDA Version: 12.7" and "CUDA UMD Version: 13.5")
  driver_ok(version, need=MIN_CUDA) -> bool; MIN_CUDA = (13, 0)
  main: exit 2 (LOUD message) when the version parses and is below MIN_CUDA, or when ONE jitted physics step of the
    stage-1 env on the default jax backend raises or gives non-finite qpos / no time advance, or when the backend is
    not a GPU; an unparsable version is not a pass by itself: the physics step still decides.
Wiring: cloud_run_stage1.sh and cloud_run_stage2.sh run it before the speed test and stop on a non-zero exit."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def mod():
    spec = importlib.util.spec_from_file_location("cloud_preflight", ROOT / "scripts/cloud_preflight.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


OLD = "| NVIDIA-SMI 565.57.01    Driver Version: 565.57.01    CUDA Version: 12.7     |"
NEW = "| NVIDIA-SMI 620.70.03              KMD Version: 621.14        CUDA UMD Version: 13.5     |"


def test_parse_both_header_formats():
    m = mod()
    assert m.parse_cuda_version(OLD) == (12, 7)
    assert m.parse_cuda_version(NEW) == (13, 5)
    assert m.parse_cuda_version("no gpu here") is None


def test_driver_gate():
    m = mod()
    assert m.MIN_CUDA == (13, 0)
    assert m.driver_ok((12, 7)) is False and m.driver_ok((13, 0)) is True and m.driver_ok((13, 2)) is True


def test_run_scripts_call_it_before_the_speed_test():
    for s in ("scripts/cloud_run_stage1.sh", "scripts/cloud_run_stage2.sh"):
        src = (ROOT / s).read_text()
        i = src.index("scripts/cloud_preflight.py")
        assert "exit 2" in src[i:i + 300], s
        assert i < src.index('echo "== speed test'), s          # the speed test itself, not a comment mentioning it
