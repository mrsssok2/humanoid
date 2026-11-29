"""Held-out tests (committed before the code): stage-2 cores that need no jax - reference playback, curriculum,
warm-start network surgery, motion-bank rules. Design: docs/rl_phase2_plan.md section 11; thresholds `stage2:`.

Spec (numbers pinned here):
  humanoid_rl.stage2.reference
    * causal_indices(t) -> (t, t-1, t-2) clamped at 0; the policy observation never indexes a frame > t.
    * ramp(t_s, RAMP_S=0.5) in [0, 1]: reference = default + ramp * (clip - default) (start from the standing pose).
    * N_REF_FEATURES = 3 * 29 + 5 = 92 (3 frames of 29 joint targets rel. default, root vel body (3), height, yaw rate).
    * hop_ok(base_z, max_rise=0.10): max(base_z) - base_z[0] <= max_rise.
    * split_ids(motion_set, which) -> clip IDs of 'train' or 'heldout'; a held-out ID never appears in 'train'
      (raises if the file says otherwise).
  humanoid_rl.stage2.curriculum (array-library agnostic: xp = numpy or jax.numpy)
    * LEVELS = 1..5 (motion_set categories' `level`); P_CURRENT = 0.7; the rest uniform over easier levels.
    * ema_update(ema, success, ALPHA=0.05); promote when ema >= 0.8 and n_at_level >= 20 -> level + 1 (max 5),
      ema and n reset to 0.
    * extra_slow(ema) = 1.5 - 0.5 * min(1, ema / 0.8)   (clips start x1.5 slower, anneal to x1.0).
    * category weights within a level: 0.2 + fail_ema[cat] (failure-weighted).
  humanoid_rl.stage2.warmstart (numpy pytrees shaped like Brax PPO params)
    * widen_inputs(kernel, n_new): zero rows appended (new obs features appended at the END of the observation).
    * policy_surgery(policy_params, n_old_act=12, n_new_act=29, n_new_obs, new_scale_bias=-2.0): stage-2 action =
      [legs 12 (copied), upper 17 (loc rows zero)]; Brax head = [loc (n), scale_pre (n)].
      Property: for any stage-1 obs x and any new features f, stage-2 loc[:12] == stage-1 loc, loc[12:] == 0.
    * value_surgery: zero input rows; value identical on (x, f) for any f.
    * extend_normalizer(mean, std, summed_variance, count, n_new): mean 0, std 1 (summed_variance = count) for new dims.
"""
from __future__ import annotations

import numpy as np
import pytest
import yaml

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MSET = yaml.safe_load((ROOT / "src/humanoid_rl/eval/stage2_motion_set.yaml").read_text())


# ---------------------------------------------------------------- reference
def test_causal_indices_never_look_ahead():
    from humanoid_rl.stage2.reference import causal_indices
    for t in range(0, 50):
        idx = causal_indices(np, np.array(t))
        assert list(idx) == [t, max(t - 1, 0), max(t - 2, 0)]
        assert max(idx) <= t


def test_ramp_and_feature_count():
    from humanoid_rl.stage2.reference import N_REF_FEATURES, RAMP_S, ramp
    assert RAMP_S == 0.5 and N_REF_FEATURES == 92
    assert ramp(np, 0.0) == 0.0 and ramp(np, 0.25) == pytest.approx(0.5) and ramp(np, 2.0) == 1.0


def test_hop_filter():
    from humanoid_rl.stage2.reference import hop_ok
    z = 0.75 + np.array([0, 0.02, 0.09, 0.0])
    assert hop_ok(z) and not hop_ok(0.75 + np.array([0, 0.15, 0]))


def test_split_ids_disjoint_and_guarded():
    from humanoid_rl.stage2.reference import split_ids
    tr, ho = set(split_ids(MSET, "train")), set(split_ids(MSET, "heldout"))
    assert tr and ho and not tr & ho
    bad = {"categories": {"walk": {"level": 1, "train": ["01_01", "02_02"], "heldout": ["02_02"]}}}
    with pytest.raises(ValueError):
        split_ids(bad, "train")


# ---------------------------------------------------------------- curriculum
def test_curriculum_promotion_rule():
    from humanoid_rl.stage2 import curriculum as C
    assert C.LEVELS == (1, 2, 3, 4, 5) and C.P_CURRENT == 0.7 and C.ALPHA == 0.05
    lvl, ema, n = C.promote(np, np.array(2), np.array(0.81), np.array(25))
    assert (int(lvl), float(ema), int(n)) == (3, 0.0, 0)
    assert int(C.promote(np, np.array(2), np.array(0.81), np.array(10))[0]) == 2      # too few episodes
    assert int(C.promote(np, np.array(2), np.array(0.79), np.array(99))[0]) == 2      # not good enough
    assert int(C.promote(np, np.array(5), np.array(0.99), np.array(99))[0]) == 5      # top level stays
    assert float(C.ema_update(np, np.array(0.5), np.array(1.0))) == pytest.approx(0.525)


def test_level_sampling_70_30():
    from humanoid_rl.stage2 import curriculum as C
    rng = np.random.default_rng(0)
    u = rng.uniform(size=(20000, 2))
    lv = np.array([int(C.sample_level(np, np.array(4), a, b)) for a, b in u])
    assert abs(np.mean(lv == 4) - 0.7) < 0.02
    for k in (1, 2, 3):
        assert abs(np.mean(lv == k) - 0.1) < 0.02
    assert set(np.unique([int(C.sample_level(np, np.array(1), a, b)) for a, b in u[:500]])) == {1}


def test_extra_slow_and_category_weights():
    from humanoid_rl.stage2 import curriculum as C
    assert C.extra_slow(np, np.array(0.0)) == pytest.approx(1.5)
    assert C.extra_slow(np, np.array(0.4)) == pytest.approx(1.25)
    assert C.extra_slow(np, np.array(0.95)) == pytest.approx(1.0)
    w = C.category_weights(np, np.array([0.0, 0.5]))
    assert w == pytest.approx([0.2, 0.7])


# ---------------------------------------------------------------- warm start
def _mlp(params, x, n_layers, act=lambda h: h / (1 + np.exp(-h))):
    h = x
    for k in range(n_layers):
        p = params["params"][f"hidden_{k}"]
        h = h @ p["kernel"] + p["bias"]
        if k < n_layers - 1:
            h = act(h)
    return h


def _brax_like(rng, sizes):
    return {"params": {f"hidden_{k}": {"kernel": rng.normal(size=(a, b)) * 0.3, "bias": rng.normal(size=b) * 0.1}
                       for k, (a, b) in enumerate(zip(sizes[:-1], sizes[1:]))}}


def test_policy_surgery_reproduces_stage1_exactly():
    from humanoid_rl.stage2.warmstart import policy_surgery
    rng = np.random.default_rng(0)
    n_obs, n_new = 86, 109
    old = _brax_like(rng, [n_obs, 64, 32, 2 * 12])
    new = policy_surgery(old, n_old_act=12, n_new_act=29, n_new_obs=n_new, new_scale_bias=-2.0)
    for _ in range(5):
        x, f = rng.normal(size=n_obs), rng.normal(size=n_new) * 10
        o_old, o_new = _mlp(old, x, 3), _mlp(new, np.concatenate([x, f]), 3)
        assert o_new.shape == (58,)
        assert np.allclose(o_new[:12], o_old[:12])                 # leg loc identical
        assert np.allclose(o_new[12:29], 0.0)                       # upper-body residual loc = 0
        assert np.allclose(o_new[29:41], o_old[12:24])              # leg scale identical
        assert np.allclose(o_new[41:58], -2.0)                      # new scale pre-activation = bias


def test_value_surgery_and_normalizer():
    from humanoid_rl.stage2.warmstart import extend_normalizer, value_surgery
    rng = np.random.default_rng(1)
    old = _brax_like(rng, [120, 32, 1])
    new = value_surgery(old, n_new_obs=109)
    x, f = rng.normal(size=120), rng.normal(size=109)
    assert np.allclose(_mlp(new, np.concatenate([x, f]), 2), _mlp(old, x, 2))
    mean, std, sv = rng.normal(size=86), rng.uniform(0.5, 2, 86), rng.uniform(1, 5, 86)
    m2, s2, sv2 = extend_normalizer(mean, std, sv, count=1000.0, n_new=109)
    assert m2.shape == (195,) and np.allclose(m2[:86], mean) and np.allclose(m2[86:], 0)
    assert np.allclose(s2[:86], std) and np.allclose(s2[86:], 1) and np.allclose(sv2[86:], 1000.0)
