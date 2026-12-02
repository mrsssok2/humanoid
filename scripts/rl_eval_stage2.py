#!/usr/bin/env python3
"""DEV / held-out evaluation of a STAGE-2 policy (G1TrackEnv, eval mode) against docs/rl_phase2_thresholds.yaml `stage2`.

    python scripts/rl_eval_stage2.py OUT_DIR --policy CKPT/export/policy.json --bank DEV.npz [--set dev]
           [--variant v4a] [--seeds 3] [--max-segments N]   # N: a partial (smaller) check, reported PARTIAL, never PASS

--set dev (default): the DEV bank (scripts/build_motion_bank.py DEV.npz --split dev --fetch; never trained on).
--set heldout: only after the user has reviewed the DEV result (--split heldout bank). The bank records its split;
a mismatch (or a bank without one) is refused. Same `stage2` thresholds for both; DEV verdicts start with "DEV ".
--variant: the stage-1 variant the stage-2 env is built on (default: the policy export's meta.base_variant).
Every (held-out segment x seed) runs batched (vmap + scan), nominal (no DR, no pushes), at the cap-limited speed
(no extra slow-down), causally (the env never shows future frames; test_g1_track_env.py::test_causal_observation).
Per segment: completed (played to the end, no fall, no key body > the level-1 threshold), joint RMS, key-point MPJPE
(pelvis frame), root drift per 10 s vs the integrated reference path, target-limit and speed-cap violations.
Stand: a 20 s standing reference. NOT RUN (reported, never PASS): DR + pushes falls, stop test.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_rl", "humanoid_common", "humanoid_safety", "humanoid_teleop")]
TH = yaml.safe_load(open(ROOT / "docs/rl_phase2_thresholds.yaml"))["stage2"]
MSET = yaml.safe_load(open(ROOT / "src/humanoid_rl/eval/stage2_motion_set.yaml"))


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--policy", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--set", default="dev", choices=["dev", "heldout"])
    ap.add_argument("--variant", default=None, help="stage-1 base variant (default: the policy's meta.base_variant)")
    ap.add_argument("--seeds", type=int, default=TH["seeds_per_clip"])
    ap.add_argument("--max-segments", type=int, default=None)
    ap.add_argument("--gate-in-env", action="store_true",
                    help="evaluate under the live RLGate clamp + rate limit (as trained with --gate-in-env; INC-0071)")
    return ap.parse_args(argv)


def check_split(bank_split, which):
    if bank_split != which:
        raise SystemExit(f"bank split {bank_split!r} != --set {which!r}: build the bank with --split {which}")


def scan_length(T, ramp_s_max, dt):
    """Steps to play a T-frame segment to its end: the ramp-in HOLDS frame 0 for up to ramp_s_max, plus a margin."""
    return int(T + int(np.ceil(ramp_s_max / dt)) + 5)


def stand_bank(default_pose, kp_default, T, dt):
    """The 20 s stand reference: the standing pose's joints AND key bodies on every frame, no root motion."""
    from humanoid_rl.stage2.reference import MotionBank
    return MotionBank(joints=np.broadcast_to(np.asarray(default_pose, np.float32), (1, T, 29)).copy(),
                      root_vel=np.zeros((1, T, 3), np.float32), height=np.zeros((1, T), np.float32),
                      yaw_rate=np.zeros((1, T), np.float32),
                      keypoints=np.broadcast_to(np.asarray(kp_default, np.float32), (1, T, 8, 3)).copy(),
                      length=np.array([T], np.int32), level=np.array([1], np.int32), category=np.array([0], np.int32),
                      ids=np.array(["stand"]), dt=dt)


def judge(per, stand, cats_of, th, which, partial):
    """Checks {name: (pass, value)} + verdict from per-(segment x seed) records (rules: test_stage2_dev_heldout.py)."""
    by_cat = defaultdict(list)
    for r in per:
        for c in cats_of(r["segment"]) or ["(unlisted)"]:
            by_cat[c].append(r)
    comp = {c: float(np.mean([r["completed"] for r in rs])) for c, rs in by_cat.items()}
    done_rs = [r for r in per if r["completed"]]
    mean = lambda k, rs: float(np.mean([r[k] for r in rs])) if rs else None  # noqa: E731
    jr, mp, dr = mean("joint_rms", done_rs), mean("mpjpe", done_rs), mean("drift_per_10s", done_rs)
    jr_cat = {c: mean("joint_rms", [r for r in rs if r["completed"]])
              for c, rs in by_cat.items() if any(r["completed"] for r in rs)}
    frames = sum(r["frames"] for r in per)
    checks = {}
    for c, need in th["completion_min"].items():
        checks[f"completion_{c}"] = (c in comp and comp[c] >= need, comp.get(c, f"no {which} segment evaluated"))
    checks["joint_rms"] = (jr is not None and jr <= th["joint_rms_max_rad"], jr)
    checks["joint_rms_per_category"] = (bool(jr_cat) and max(jr_cat.values()) <= th["joint_rms_max_rad_per_category"],
                                        jr_cat)
    checks["keypoint_mpjpe"] = (mp is not None and mp <= th["keypoint_mpjpe_max_m"], mp)
    checks["root_drift_per_10s"] = (dr is not None and dr <= th["root_drift_max_m_per_10s"], dr)
    st = th["stand_20s"]
    checks["stand_20s"] = (stand["falls"] <= st["falls_max"] and stand["drift_m"] <= st["drift_max_m"], dict(stand))
    lim = sum(r["out_of_limit_frames"] for r in per)
    checks["targets_in_limits"] = (lim <= th["limits"]["target_outside_limits_frames_max"], lim)
    spd = sum(r["over_speed_frames"] for r in per) / max(frames, 1)
    checks["speed_caps"] = (spd <= th["limits"]["speed_violation_frame_fraction_max"], spd)
    ok = all(v[0] for v in checks.values())
    verdict = "FAIL" if not ok else ("PARTIAL-PASS (subset)" if partial else "PASS (nominal part)")
    return checks, ("DEV " + verdict if which == "dev" else verdict)


def main():
    a = parse_args()

    import jax
    import jax.numpy as jp

    from humanoid_rl.stage2.reference import MotionBank, categories_of, categories_of_dev, load_dev_set
    from humanoid_rl.train.g1_track_env import G1TrackEnv, default_config

    pol = json.load(open(a.policy))
    Ws = [jp.array(w, jp.float32) for w in pol["weights"]]
    Bs = [jp.array(b, jp.float32) for b in pol["biases"]]
    mean, std = jp.array(pol["obs_mean"], jp.float32), jp.array(pol["obs_std"], jp.float32)
    if len(pol["biases"][-1]) != 29:
        raise SystemExit(f"policy has {len(pol['biases'][-1])} outputs; a stage-2 policy has 29")
    variant = a.variant or (pol.get("meta") or {}).get("base_variant")
    if not variant:
        raise SystemExit("unknown stage-1 base variant: pass --variant (the policy export does not record it)")
    bank = MotionBank.load(a.bank)
    check_split(bank.split, a.set)

    def policy(obs):
        h = (obs - mean) / std
        for k, (w, b) in enumerate(zip(Ws, Bs)):
            h = h @ w + b
            if k < len(Ws) - 1:
                h = h * jax.nn.sigmoid(h) if pol["activation"] in ("swish", "silu") else jax.nn.elu(h)
        return jp.tanh(h)

    def run(bank, cases):
        cfg = default_config(variant)
        cfg.push_config.enable = False
        if a.gate_in_env:
            cfg.stage2.update(gate=1.0)
        env = G1TrackEnv(bank=bank, config=cfg, eval_mode=True)
        T = int(bank.joints.shape[1])
        lo, hi = (jp.asarray(x) for x in env._mj_model.jnt_range[1:].T)
        from humanoid_rl.mjcf import expected_limits
        ours = expected_limits()
        lo = jp.maximum(lo, jp.asarray([ours[n][0] for n in env._joint_names]))
        hi = jp.minimum(hi, jp.asarray([ours[n][1] for n in env._joint_names]))

        def episode(key, clip):
            st = env.reset(key)
            info = dict(st.info)
            info["clip"], info["slow"] = clip, jp.ones(())
            st = st.replace(info=info)
            q0 = st.data.qpos
            yaw0 = 2 * jp.arctan2(q0[6], q0[3])
            carry = (st, jp.zeros(()), jp.array([q0[0], q0[1]]), yaw0, jp.zeros(()), st.data.ctrl)

            def body(c, _):
                st, alive, pref, yref, t_alive, prev_t = c
                info = st.info
                t = jp.floor(info["ref_t"]).astype(jp.int32)
                q_ref, v_ref, _, yaw_rate, kp_ref = env._ref(info, t)
                n_len = env._b_len[info["clip"]]
                finishing = info["ref_t"] + 1.0 >= (n_len - 1).astype(jp.float32)
                st2 = env.step(st, policy(st.obs["state"]))
                d = st2.data
                live = alive < 0.5
                q = d.qpos[7:]
                R = d.xmat[env._pelvis_id].reshape(3, 3)
                kp = (d.xpos[env._kp_ids] - d.xpos[env._pelvis_id]) @ R
                c_, s_ = jp.cos(yref), jp.sin(yref)
                pref2 = pref + env.dt * jp.array([c_ * v_ref[0] - s_ * v_ref[1], s_ * v_ref[0] + c_ * v_ref[1]])
                tgt = st2.info["motor_targets"]
                out = dict(
                    live=live, done=(st2.done > 0) & live, finished=(st2.done > 0) & finishing & live,
                    sq_joint=jp.mean(jp.square(q - q_ref)), kp_err=jp.mean(jp.linalg.norm(kp - kp_ref, axis=-1)),
                    drift=jp.linalg.norm(d.qpos[0:2] - pref2),
                    out_lim=jp.any((tgt < lo - 1e-6) | (tgt > hi + 1e-6)),
                    over_speed=jp.any(jp.abs(tgt - prev_t) / env.dt > env._all_caps + 1e-6),
                    # what the policy ASKED for vs the gate's input (= tgt when the gate is off)
                    raw_over=jp.any(jp.abs(st2.info["raw_targets"] - prev_t) / env.dt > env._all_caps + 1e-6),
                    gate_active=st2.info["gate_active"] > 0.5)
                alive2 = jp.maximum(alive, (st2.done > 0).astype(jp.float32))
                return (st2, alive2, pref2, yref + env.dt * yaw_rate, t_alive + live * env.dt, tgt), out
            _, out = jax.lax.scan(body, carry, None, length=scan_length(T, float(np.max(np.asarray(env._b_ramp))), env.dt))
            return out

        keys = jax.random.split(jax.random.PRNGKey(2024), len(cases))
        clips = jp.asarray([c for c, _ in cases], jp.int32)
        o = jax.jit(jax.vmap(episode))(keys, clips)
        return {k: np.asarray(v) for k, v in o.items()}, env.dt

    order = list(range(len(bank.ids)))
    if a.max_segments is not None:                 # a subset spread over the categories (round-robin), not the first N
        by = defaultdict(list)
        for k in order:
            by[int(bank.category[k])].append(k)
        order, i = [], 0
        while len(order) < min(a.max_segments, len(bank.ids)):
            for c in sorted(by):
                if i < len(by[c]) and len(order) < a.max_segments:
                    order.append(by[c][i])
            i += 1
    K = len(order)
    cases = [(k, s) for k in order for s in range(a.seeds)]
    o, dt = run(bank, cases)
    per = []
    for i, (k, s) in enumerate(cases):
        live = o["live"][i]
        n = int(live.sum())
        dur = n * dt
        per.append({"segment": str(bank.ids[k]), "seed": s, "completed": bool(o["finished"][i].any()),
                    "fell_or_strayed": bool(o["done"][i].any() and not o["finished"][i].any()),
                    "joint_rms": float(np.sqrt(np.mean(o["sq_joint"][i][live]))) if n else None,
                    "mpjpe": float(np.mean(o["kp_err"][i][live])) if n else None,
                    "drift_per_10s": float(o["drift"][i][live][-1] / max(dur, 1e-6) * 10.0) if n else None,
                    "out_of_limit_frames": int(o["out_lim"][i][live].sum()),
                    "over_speed_frames": int(o["over_speed"][i][live].sum()),
                    "raw_over_speed_frames": int(o["raw_over"][i][live].sum()),
                    "gate_active_frames": int(o["gate_active"][i][live].sum()), "frames": n})
    # stand 20 s
    T_st = int(round(20.0 / dt))
    from humanoid_rl.train.g1_track_env import G1TrackEnv as _E
    _e = _E(bank=bank, config=default_config(variant))
    stand = stand_bank(np.asarray(_e._default_pose), np.asarray(_e._kp_default), T_st, dt)
    os_, _ = run(stand, [(0, s) for s in range(a.seeds)])
    stand_falls = int(sum(bool(os_["done"][i].any() and not os_["finished"][i].any()) for i in range(a.seeds)))
    stand_drift = float(max(os_["drift"][i][os_["live"][i]][-1] for i in range(a.seeds)))

    if a.set == "dev":
        dev_set = load_dev_set()
        cats_of = lambda seg: categories_of_dev(dev_set, seg.split("#")[0])  # noqa: E731
    else:
        cats_of = lambda seg: categories_of(MSET, seg.split("#")[0], "heldout")  # noqa: E731
    partial = a.max_segments is not None or a.seeds < TH["seeds_per_clip"]
    checks, verdict = judge(per, {"falls": stand_falls, "drift_m": stand_drift}, cats_of, TH, a.set, partial)
    not_run = ["randomised falls (DR + pushes)", "stop test", "measured joint over-limit (only targets checked)"]
    ok = all(v[0] for v in checks.values())
    n_fr = max(1, sum(e["frames"] for e in per))
    gate = {"active_frame_fraction": sum(e["gate_active_frames"] for e in per) / n_fr,
            "raw_over_speed_frame_fraction": sum(e["raw_over_speed_frames"] for e in per) / n_fr}
    if a.gate_in_env:   # user decision 2026-12-02 (plan 29): a gated speed_caps pass never counts toward stage 2
        gate["speed_caps_counted"] = False
        gate["note"] = "speed_caps measures the GATED command (~0 by construction); raw_over_speed_frame_fraction is the speed measure"
    print("gate (reported, not judged):", gate)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump({"set": a.set, "base_variant": variant, "policy": a.policy, "bank": a.bank, "segments": K, "seeds": a.seeds, "verdict": verdict,
               "gate_in_env": bool(a.gate_in_env), "gate": gate,
               "checks": {k: {"pass": bool(v[0]), "value": v[1]} for k, v in checks.items()}, "not_run": not_run,
               "episodes": per}, open(Path(a.out) / "result.json", "w"), indent=1, default=float)
    for k, v in checks.items():
        print(f"{'PASS' if v[0] else 'FAIL'} {k}: {v[1]}")
    print("NOT RUN:", "; ".join(not_run))
    print(f"rl_eval_stage2 ({verdict})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
