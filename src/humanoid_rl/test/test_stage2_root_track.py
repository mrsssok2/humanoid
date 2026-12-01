"""Stage-2 root tracking (committed 2026-12-01 BEFORE the code; flag --root-track, default OFF). Smoke on Vast: root
drift 0.46 -> 1.10 m/10 s and stand drift 0.27 -> 1.00 m after 5M steps - no stage-2 reward tracks the root.

Spec humanoid_rl.stage2.roottrack (xp = numpy or jax.numpy):
  integrate(xp, ref_xy, ref_yaw, v_body_xy, yaw_rate, dt) -> (ref_xy', ref_yaw'): the reference root path in the world,
      the same integration the evaluator's root-drift check uses (yaw first, then the body velocity rotated by it).
  terms(xp, xy, yaw, ref_xy, ref_yaw, base_v_xy, standing, sig_pos=0.3, sig_heading=0.3) ->
      track_root_pos = exp(-|xy - ref_xy|^2 / sig_pos^2), track_root_heading = exp(-wrap(yaw - ref_yaw)^2 / sig^2)
      (wrapped to (-pi, pi]), stand_drift = |base_v_xy|^2 if standing else 0 (scaled NEGATIVE in the reward).
  STANDING_EPS = 0.05: the reference counts as standing when |v_body_xy| and |yaw_rate| are both below it.
G1TrackEnv: cfg.stage2 root_pos / root_heading / stand_drift weights 0.0 by default (OFF); rl_train_stage2.py
  --root-track sets 1.0 / 0.5 / -1.0 and records root_track in meta / DONE; cloud_run_stage2.sh --root-track passes it on.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]


def test_integrate_straight_and_turning():
    from humanoid_rl.stage2.roottrack import integrate
    xy, yaw = np.zeros(2), 0.0
    for _ in range(50):
        xy, yaw = integrate(np, xy, yaw, np.array([0.5, 0.0]), 0.0, 0.02)
    assert np.allclose(xy, [0.5, 0.0]) and yaw == 0.0
    xy, yaw = np.zeros(2), np.pi / 2
    xy, yaw = integrate(np, xy, yaw, np.array([1.0, 0.0]), 0.0, 0.1)            # heading +y: moves along +y
    assert np.allclose(xy, [0.0, 0.1], atol=1e-9)
    _, yaw = integrate(np, np.zeros(2), 0.0, np.zeros(2), 0.5, 0.02)
    assert yaw == pytest.approx(0.01)


def test_terms_values_and_heading_wrap():
    from humanoid_rl.stage2.roottrack import STANDING_EPS, terms
    t = terms(np, np.zeros(2), 0.0, np.zeros(2), 0.0, np.zeros(2), True)
    assert t["track_root_pos"] == pytest.approx(1.0) and t["track_root_heading"] == pytest.approx(1.0)
    assert t["stand_drift"] == pytest.approx(0.0)
    t = terms(np, np.array([0.3, 0.0]), 0.0, np.zeros(2), 0.0, np.array([0.2, 0.1]), True)
    assert t["track_root_pos"] == pytest.approx(np.exp(-1.0)) and t["stand_drift"] == pytest.approx(0.05)
    t = terms(np, np.zeros(2), np.pi - 0.1, np.zeros(2), -np.pi + 0.1, np.array([0.2, 0.1]), False)
    assert t["track_root_heading"] == pytest.approx(np.exp(-(0.2 / 0.3) ** 2))      # 0.2 rad apart, not 6.08
    assert t["stand_drift"] == 0.0                                                    # not standing: no penalty
    assert STANDING_EPS == 0.05


def test_flag_default_off_and_wiring():
    src_env = (ROOT / "src/humanoid_rl/humanoid_rl/train/g1_track_env.py").read_text()
    assert "root_pos=0.0" in src_env and "root_heading=0.0" in src_env and "stand_drift=0.0" in src_env
    tr = (ROOT / "scripts/rl_train_stage2.py").read_text()
    assert '"--root-track", action="store_true"' in tr and "root_track" in tr
    cloud = (ROOT / "scripts/cloud_run_stage2.sh").read_text()
    assert "--root-track)" in cloud


def test_env_root_track_rewards(tmp_path):
    jax = pytest.importorskip("jax")
    pytest.importorskip("mujoco_playground")
    from humanoid_rl.stage2.reference import MotionBank
    from humanoid_rl.train.g1_track_env import G1TrackEnv, default_config
    K, T = 2, 80
    bank = MotionBank(joints=np.zeros((K, T, 29), np.float32), root_vel=np.zeros((K, T, 3), np.float32),
                      height=np.zeros((K, T), np.float32), yaw_rate=np.zeros((K, T), np.float32),
                      keypoints=np.zeros((K, T, 8, 3), np.float32), length=np.full(K, T, np.int32),
                      level=np.ones(K, np.int32), category=np.zeros(K, np.int32), ids=np.array(["a#0", "b#0"]),
                      dt=0.02, split="train")
    bank.root_vel[:, :, 0] = 0.5                                                       # walk forward 0.5 m/s
    cfg = default_config("v4a")
    assert cfg.stage2["root_pos"] == 0.0 and cfg.stage2["root_heading"] == 0.0 and cfg.stage2["stand_drift"] == 0.0
    cfg.stage2.update(root_pos=1.0, root_heading=0.5, stand_drift=-1.0)
    env = G1TrackEnv(bank=bank, config=cfg, eval_mode=True)
    st = jax.jit(env.reset)(jax.random.PRNGKey(0))
    x0 = np.asarray(st.info["ref_xy"]).copy()
    yaw0 = float(st.info["ref_yaw"])                       # the reset heading is randomised: measure along it
    step = jax.jit(env.step)
    for _ in range(40):
        st = step(st, jax.numpy.zeros(29))
    dx = float((np.asarray(st.info["ref_xy"]) - x0) @ np.array([np.cos(yaw0), np.sin(yaw0)]))
    assert 0.0 < dx <= 0.5 * 40 * 0.02 + 1e-6                                        # the reference path advanced
    for k in ("track_root_pos", "track_root_heading", "stand_drift"):
        assert f"reward/{k}" in st.metrics


# ---------------------------------------------------------------- linear (non-saturating) root penalty (2026-12-01)
def test_terms_linear_errors_never_saturate():
    """Root-track smoke on Vast: stand drift 1.00 -> 0.20 but moving root drift 1.10 -> 1.07. The exp kernel (sigma
    0.3 m) gives ~0 reward and ~0 gradient beyond ~0.6 m, where most walking segments end at ~1 m / 10 s.
    Spec: terms(...) also returns root_pos_err = |xy - ref_xy| (m) and root_heading_err = |wrap(yaw - ref_yaw)| (rad),
    scaled NEGATIVE by the weights root_pos_lin / root_heading_lin (0.0 by default = OFF);
    rl_train_stage2.py --root-track-linear (default off): root_pos_lin -1.0, root_heading_lin -0.5, the exp root terms 0,
    stand_drift -1.0 (kept); recorded as root_track_linear in meta / DONE."""
    from humanoid_rl.stage2.roottrack import terms
    for e in (0.1, 1.0, 3.0):
        t = terms(np, np.array([e, 0.0]), 0.0, np.zeros(2), 0.0, np.zeros(2), False)
        assert t["root_pos_err"] == pytest.approx(e)
    t = terms(np, np.zeros(2), np.pi - 0.1, np.zeros(2), -np.pi + 0.1, np.zeros(2), False)
    assert t["root_heading_err"] == pytest.approx(0.2)
    env_src = (ROOT / "src/humanoid_rl/humanoid_rl/train/g1_track_env.py").read_text()
    assert "root_pos_lin=0.0" in env_src and "root_heading_lin=0.0" in env_src
    tr = (ROOT / "scripts/rl_train_stage2.py").read_text()
    assert '"--root-track-linear", action="store_true"' in tr and "root_track_linear" in tr
