"""Stage-2 env on the warm-start's stage-1 variant (committed 2026-12-01 BEFORE the code; plan section 22). Skipped
without jax; run on CPU ONLY:  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= .venv-train/bin/python -m pytest \
    -o addopts=--import-mode=importlib -q -p no:cacheprovider src/humanoid_rl/test/test_g1_track_env_variant.py
Spec: g1_track_env.default_config(variant) (variant REQUIRED) = the stage-1 legs config of that variant (v2/v3/v4
switches, wrist kp, tracking sigma, action_rate, ...) with the stage-2 changes on top (external upper body; pose,
stand_still, hip/knee deviation, feet_phase, feet_air_time scales 0; cfg.stage2). Today it silently used v1."""
from __future__ import annotations

import pytest

pytest.importorskip("jax")
pytest.importorskip("mujoco_playground")


def test_track_config_is_built_on_the_given_variant():
    from humanoid_rl.train.g1_legs_env import default_config as legs
    from humanoid_rl.train.g1_track_env import default_config as track
    with pytest.raises(TypeError):
        track()
    t, l = track("v4a"), legs("v4a")
    assert t.v2 == l.v2 and t.v3 == l.v3 and t.v4 == l.v4
    assert t.reward_config.tracking_sigma == l.reward_config.tracking_sigma
    assert t.upper_body["external"] is True and "stage2" in t
    for k, v in l.reward_config.scales.items():
        if k in ("pose", "stand_still", "joint_deviation_hip", "joint_deviation_knee", "feet_phase", "feet_air_time"):
            assert t.reward_config.scales[k] == 0.0
        else:
            assert t.reward_config.scales[k] == v, k
