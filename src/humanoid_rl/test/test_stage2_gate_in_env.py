"""Stage-2 round 2: train UNDER the safety gate's own limits (tests committed 2026-12-02 BEFORE the code; INC-0071).
Live, the RLGate rate-limited 216 of 278 targets of p021M before the fall: the policy acts under a rate limit it never
trained with (DEV speed_caps 0.895). Flag --gate-in-env (default OFF everywhere) puts the SAME gate into G1TrackEnv.
Spec:
  humanoid_rl.stage2.gate:
    gate_step(xp, prev, raw, lo, hi, step_max) -> (gated, active): clamp raw to [lo, hi], then move from prev by at most
      step_max per joint (RLGate._move); active = 1.0 when any joint was clamped or rate-limited, else 0.0.
    gate_arrays(names, rate_hz=50.0) -> (lo, hi, step_max) lists in `names` order, from humanoid_safety.rl_gate.rl_limits
      (URDF + safety.yaml; no numbers in code), step_max = cap / rate_hz.
  G1TrackEnv: cfg.stage2["gate"] = 0.0 (off) by default. With gate > 0: the 29 targets the step would send (legs after
    the env's own clip, upper = ub_target) are gated against the previous step's motor_targets (actuator ctrl on an
    episode's first step) BEFORE the parent step, so info["motor_targets"] obeys the gate; info["raw_targets"] keeps
    the pre-gate targets, info["gate_active"] the flag; the speed-cap terms use the RAW target speed (what the policy
    asked for) when the gate is on. Off: behaviour unchanged.
  rl_train_stage2.py: --gate-in-env (cfg.stage2 gate = 1.0) and --init-from-stage2 CKPT (fine-tune: restore_params =
    that stage-2 checkpoint's (normalizer, policy, value); its run's DONE base_variant must equal --base-variant; used only
    when the run has no own session yet); both recorded in meta / DONE and the export meta.
  rl_eval_stage2.py --gate-in-env: same env setting; result.json gets "gate_in_env": true and "gate":
    {"active_frame_fraction", "raw_over_speed_frame_fraction"} (reported; the judge() checks are unchanged).
  cloud_run_stage2.sh: --gate-in-env (training AND every DEV eval), --init-stage2 PATH (tarball extracted safely, or a
    checkpoint folder), --tag NAME (run folder stage2_<variant>_<tag>); cloud_preflight.py and both y/N stops stay."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]


def test_gate_step_matches_rlgate():
    from humanoid_rl.stage2.gate import gate_step
    from humanoid_safety.rl_gate import RLGate
    names = ["a", "b", "c"]
    lim = {"a": (-1.0, 1.0), "b": (0.0, 2.0), "c": (-0.5, 0.5)}
    caps = {"a": 5.0, "b": 6.0, "c": 2.5}
    g = RLGate(lim, caps, rate_hz=50.0, stale_timeout_s=0.3)
    g.reset({"a": 0.0, "b": 0.5, "c": 0.0})
    lo, hi = np.array([lim[n][0] for n in names]), np.array([lim[n][1] for n in names])
    smax = np.array([caps[n] / 50.0 for n in names])
    prev = np.array([0.0, 0.5, 0.0])
    rng = np.random.default_rng(0)
    for k in range(200):
        raw = prev + rng.normal(0, 0.15, 3) if k % 7 else rng.uniform(-3, 3, 3)
        c = g.step(dict(zip(names, raw)), 1.0 + k * 0.02, "track", 1.0 + k * 0.02, {}, True, False, False)
        gated, active = gate_step(np, prev, raw, lo, hi, smax)
        assert np.allclose(gated, [c.q[n] for n in names], atol=1e-12)
        assert float(active) == (0.0 if c.status == "ok" else 1.0)
        prev = gated


def test_gate_arrays_come_from_safety_yaml():
    from humanoid_common.kinematics import URDFModel
    from humanoid_common.paths import G1PL_URDF
    from humanoid_rl.runtime.obs_layout import STOCK_G1_JOINTS
    from humanoid_rl.stage2.gate import gate_arrays
    from humanoid_safety.config import load_safety_config
    from humanoid_safety.rl_gate import rl_limits
    names = list(STOCK_G1_JOINTS)
    lim, caps = rl_limits(load_safety_config(), URDFModel(G1PL_URDF), names)
    lo, hi, smax = gate_arrays(names)
    assert lo == [lim[n][0] for n in names] and hi == [lim[n][1] for n in names]
    assert smax == pytest.approx([caps[n] / 50.0 for n in names])
    src = (ROOT / "src/humanoid_rl/humanoid_rl/stage2/gate.py").read_text()
    assert "rl_limits(" in src


def test_env_flag_default_off():
    src = (ROOT / "src/humanoid_rl/humanoid_rl/train/g1_track_env.py").read_text()
    assert "gate=0.0" in src


def test_trainer_eval_and_cloud_wiring():
    tr = (ROOT / "scripts/rl_train_stage2.py").read_text()
    assert "--gate-in-env" in tr and "--init-from-stage2" in tr
    assert "gate_in_env" in tr and "init_from_stage2" in tr          # meta / export
    assert "update(gate=1.0)" in tr
    ev = (ROOT / "scripts/rl_eval_stage2.py").read_text()
    assert "--gate-in-env" in ev and "active_frame_fraction" in ev and "raw_over_speed_frame_fraction" in ev
    assert '"speed_caps_counted"] = False' in ev        # user decision 2026-12-02: gated speed_caps never counts
    cl = (ROOT / "scripts/cloud_run_stage2.sh").read_text()
    for s in ("--gate-in-env", "--init-stage2", "--tag", "cloud_preflight.py", "[y/N]"):
        assert s in cl, s


@pytest.fixture(scope="module")
def envs():
    pytest.importorskip("jax")
    pytest.importorskip("mujoco_playground")
    from humanoid_rl.stage2.reference import MotionBank
    bank_p = ROOT / "rl_runs/stage2_banks_v4a/stage2_v4a/banks/dev.npz"
    if not bank_p.exists():
        pytest.skip("no local DEV bank")
    from humanoid_rl.train.g1_track_env import G1TrackEnv, default_config
    bank = MotionBank.load(str(bank_p))
    c_on = default_config("v4a")
    c_on.stage2.update(gate=1.0)
    return G1TrackEnv(bank=bank, config=default_config("v4a")), G1TrackEnv(bank=bank, config=c_on)


def test_env_gate_bounds_the_motor_targets(envs):
    import jax
    import jax.numpy as jp
    from humanoid_rl.runtime.obs_layout import STOCK_G1_JOINTS
    from humanoid_rl.stage2.gate import gate_arrays
    off, on = envs
    lo, hi, smax = (np.asarray(x) for x in gate_arrays(list(STOCK_G1_JOINTS)))
    assert list(on._joint_names)[:29] == list(STOCK_G1_JOINTS)
    step_on, step_off = jax.jit(on.step), jax.jit(off.step)
    s_on = jax.jit(on.reset)(jax.random.PRNGKey(1))
    s_off = jax.jit(off.reset)(jax.random.PRNGKey(1))
    prev_on = np.asarray(s_on.data.ctrl)
    rng = np.random.default_rng(1)
    raw_exceeds = 0
    for k in range(12):
        a = jp.asarray(rng.choice([-1.0, 1.0], 29) * (1.0 if k % 2 else 0.2), jp.float32)
        s_on, s_off = step_on(s_on, a), step_off(s_off, a)
        mt = np.asarray(s_on.info["motor_targets"])
        assert np.all(mt >= lo - 1e-5) and np.all(mt <= hi + 1e-5)
        assert np.all(np.abs(mt - prev_on) <= smax + 1e-5)
        raw = np.asarray(s_on.info["raw_targets"])
        if np.any(np.abs(raw - mt) > 1e-4):
            raw_exceeds += 1
            assert float(s_on.info["gate_active"]) == 1.0
        prev_on = mt
    assert raw_exceeds >= 6                                         # full-scale actions always need the gate
    mt_off = np.asarray(s_off.info["motor_targets"])
    assert "raw_targets" in s_off.info and float(s_off.info["gate_active"]) == 0.0
    assert np.isfinite(mt_off).all()
