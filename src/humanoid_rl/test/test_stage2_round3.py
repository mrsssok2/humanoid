"""Round 3 (tests committed 2026-12-03 BEFORE the code; plan section 30). Round 2 (p021M fine-tuned under the gate) moved
the policy's over-cap requests only 0.869 -> 0.863 in 5M steps: the bounded summed term (sigma 50 rad/s, weight 1) is
too weak a signal. Round 3 adds a per-joint, near-count penalty on the RAW (pre-gate) target speed.
Spec:
  humanoid_rl.stage2.speedcap.count_excess(xp, speed, caps, scale=1.0) = mean over joints of 1 - exp(-max(0, speed - caps)
    / scale): 0 at/below the caps, < 1 always, -> fraction of joints over the cap for large excess.
  G1TrackEnv: cfg.stage2 raw_speed_count = 0.0 (OFF) by default; term "raw_speed_count" on the RAW target speed (gate on)
    logged as reward/raw_speed_count (also present, 0-weighted, in reset metrics).
  rl_train_stage2.py --raw-speed-penalty W: cfg.stage2 raw_speed_count = -W; refused without --gate-in-env; recorded in
    meta / DONE / export meta as raw_speed_penalty.
  cloud_run_stage2.sh --raw-speed-penalty W passes it on; before STOP 1 it runs scripts/stage2_stop1.py and prints its
    verdict (the user still answers y/N).
  scripts/stage2_stop1.py: stop1(step0_eps, smoke_eps, cats_of, ep_len_first, ep_len_last) -> (stop, reasons), on the
    SAME segments (step 0 = mean over its seeds of the segments the smoke ran):
      completion drop > 0.15 in any category -> stop; smoke last eval episode length < 0.5 x first -> stop;
      smoke raw over-speed frame fraction > 0.95 x step 0's on those segments -> stop (futility: round 2 moved 0.7 %)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]


def stop1_mod():
    spec = importlib.util.spec_from_file_location("stage2_stop1", ROOT / "scripts/stage2_stop1.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_count_excess():
    from humanoid_rl.stage2.speedcap import count_excess
    caps = np.array([5.0, 5.0, 10.0, 10.0])
    assert count_excess(np, np.array([1.0, 5.0, 9.0, 10.0]), caps) == 0.0
    v = count_excess(np, np.array([6.0, 5.0, 10.0, 10.0]), caps)
    assert v == pytest.approx((1 - np.exp(-1.0)) / 4)
    big = count_excess(np, np.array([500.0, 500.0, 0.0, 0.0]), caps)
    assert 0.49 < big <= 0.5                    # exp(-495) underflows to 0.0 in float64: exactly 0.5


def test_flags_and_wiring():
    env = (ROOT / "src/humanoid_rl/humanoid_rl/train/g1_track_env.py").read_text()
    assert "raw_speed_count=0.0" in env and '"raw_speed_count"' in env
    tr = (ROOT / "scripts/rl_train_stage2.py").read_text()
    assert "--raw-speed-penalty" in tr and "raw_speed_penalty" in tr and "update(raw_speed_count=" in tr
    assert "--raw-speed-penalty needs --gate-in-env" in tr
    cl = (ROOT / "scripts/cloud_run_stage2.sh").read_text()
    assert "--raw-speed-penalty" in cl
    assert cl.index("scripts/stage2_stop1.py") < cl.index('read -r -p "Continue to the speed test')


def _ep(seg, done, frames=100, raw=0):
    return {"segment": seg, "completed": done, "frames": frames, "raw_over_speed_frames": raw}


def test_stop1_rules():
    m = stop1_mod()
    cats = {"a#0": ["walk"], "a#1": ["walk"], "b#0": ["kick"]}
    cats_of = lambda seg: cats[seg]  # noqa: E731
    step0 = [_ep("a#0", True, raw=80), _ep("a#0", True, raw=80), _ep("a#1", True, raw=80), _ep("b#0", True, raw=80),
             _ep("zz#9", False, raw=0)]                       # zz#9: not in the smoke -> ignored
    ok = [_ep("a#0", True, raw=40), _ep("a#1", True, raw=40), _ep("b#0", True, raw=40)]
    stop, why = m.stop1(step0, ok, cats_of, 300, 400)
    assert stop is False and why == []
    stop, why = m.stop1(step0, [_ep("a#0", True, raw=40), _ep("a#1", False, raw=40), _ep("b#0", True, raw=40)],
                        cats_of, 300, 400)
    assert stop is True and any("walk" in w for w in why)           # walk 1.0 -> 0.5
    stop, why = m.stop1(step0, ok, cats_of, 400, 150)
    assert stop is True and any("episode length" in w for w in why)
    stop, why = m.stop1(step0, [_ep(s, True, raw=78) for s in ("a#0", "a#1", "b#0")], cats_of, 300, 400)
    assert stop is True and any("over-speed" in w for w in why)     # 0.78 > 0.95 x 0.80


def test_env_term(tmp_path):
    pytest.importorskip("jax")
    pytest.importorskip("mujoco_playground")
    bank_p = ROOT / "rl_runs/stage2_banks_v4a/stage2_v4a/banks/dev.npz"
    if not bank_p.exists():
        pytest.skip("no local DEV bank")
    import jax
    import jax.numpy as jp

    from humanoid_rl.stage2.reference import MotionBank
    from humanoid_rl.train.g1_track_env import G1TrackEnv, default_config
    c = default_config("v4a")
    c.stage2.update(gate=1.0, raw_speed_count=-2.0)
    env = G1TrackEnv(bank=MotionBank.load(str(bank_p)), config=c)
    s = jax.jit(env.reset)(jax.random.PRNGKey(0))
    assert float(s.metrics["reward/raw_speed_count"]) == 0.0
    s = jax.jit(env.step)(s, jp.ones(29))
    v = float(s.metrics["reward/raw_speed_count"])
    assert 0.0 < v < 1.0
