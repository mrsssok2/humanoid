#!/usr/bin/env python3
"""Held-out evaluation of a STAGE-1 legs-only policy in the env it was trained on (Playground G1, JAX), against
docs/rl_phase2_thresholds.yaml (`fall`, `velocity_tracking`, `upper_body_disturbance`). CPU or GPU; no training.

    python scripts/rl_eval_stage1.py OUT_DIR --policy CKPT/export/policy.json [--episodes N] [--episode-s S]
                                     [--profiles a,b] [--commands a,b]

Every (velocity command x upper-body profile x seed) is one episode; all run batched (vmap + lax.scan). The upper
body follows the held-out profile sequences (eval seeds >= 1000; disturbance.Generator) - external, not the training
process. Pushes and domain randomisation are OFF here (nominal); randomised falls + the stop test are reported NOT RUN.
STAND START (INC-0056, user decision 2026-11-30, applied to DEV and held-out alike, thresholds unchanged): stand-drift
episodes (zero command) start FROM REST - zero initial base velocity (G1LegsJoystick.reset_from_rest). Before, they
inherited Playground's reset velocity U(-0.5, 0.5) m/s, rad/s per axis, so the drift included push recovery, which
belongs to the randomised / push checks. `--stand-start random` reproduces the old definition (re-scoring only).
Every case keeps its key from the FULL case list (key_index), so --profiles / --commands filters replay the same episodes.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_rl", "humanoid_common", "humanoid_safety", "humanoid_teleop")]
TH = yaml.safe_load(open(ROOT / "docs/rl_phase2_thresholds.yaml"))
DEV = "--dev" in sys.argv                          # DEV set (tunable) instead of the held-out set
EV = yaml.safe_load(open(ROOT / ("src/humanoid_rl/eval/dev_stage1.yaml" if DEV else "src/humanoid_rl/eval/eval_commands.yaml")))


def schedule_array(rows, T, dt):
    out = np.zeros((T, 3), np.float32)
    for i in range(T):
        t = i * dt
        cur = rows[0]
        for r in rows:
            if t >= r[0]:
                cur = r
        out[i] = cur[1:4]
    return out


def steady_mask(rows, T, dt, settle=2.0):
    m = np.zeros(T, bool)
    for i in range(T):
        t = i * dt
        last = max(r[0] for r in rows if t >= r[0]) if any(t >= r[0] for r in rows) else 0
        m[i] = t - last >= settle
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--policy", required=True)
    ap.add_argument("--episodes", type=int, default=TH["upper_body_disturbance"]["episodes_per_profile"])
    ap.add_argument("--episode-s", type=float, default=TH["sim"]["episode_s"])
    ap.add_argument("--profiles", default=",".join(k for k, v in EV["upper_body"].items() if v["kind"] != "clips"))
    ap.add_argument("--commands", default=",".join(EV["velocity"]))
    ap.add_argument("--dev", action="store_true", help="DEV set (src/humanoid_rl/eval/dev_stage1.yaml), not held-out")
    ap.add_argument("--variant", default="v1", choices=["v1", "v2", "v3"], help="the env variant the policy was trained on")
    ap.add_argument("--stand-start", default="rest", choices=["rest", "random"],
                    help="stand-drift episodes: rest (INC-0056 definition) or random (old: Playground reset velocity)")
    a = ap.parse_args()

    import jax
    import jax.numpy as jp

    from humanoid_rl.disturbance import Generator
    from humanoid_rl.train.g1_legs_env import G1LegsJoystick, default_config

    cfg = default_config(a.variant)
    cfg.upper_body["external"] = True
    cfg.push_config.enable = False
    env = G1LegsJoystick(config=cfg)
    dt, T = env.dt, int(round(a.episode_s / env.dt))
    pol = json.load(open(a.policy))
    Ws = [jp.array(w, jp.float32) for w in pol["weights"]]
    Bs = [jp.array(b, jp.float32) for b in pol["biases"]]
    mean, std = jp.array(pol["obs_mean"], jp.float32), jp.array(pol["obs_std"], jp.float32)

    def policy(obs):
        h = (obs - mean) / std
        for k, (w, b) in enumerate(zip(Ws, Bs)):
            h = h @ w + b
            if k < len(Ws) - 1:
                h = h * jax.nn.sigmoid(h) if pol["activation"] in ("swish", "silu") else jax.nn.elu(h)
        return jp.tanh(h)

    cases, ub, cmd, steady, key_index = [], [], [], [], []
    want_p, want_c = set(a.profiles.split(",")), set(a.commands.split(","))
    k = -1
    for p in EV["upper_body"]:                       # FULL order (default profiles x all commands x seeds) -> key index
        spec = dict(EV["upper_body"][p])
        if spec["kind"] == "clips" and p not in want_p:
            continue
        seeds = spec.pop("seeds", None) or [(500 if a.dev else 1000) + i for i in range(a.episodes)]
        for c in EV["velocity"]:
            for s in seeds[:a.episodes]:
                k += 1
                if p not in want_p or c not in want_c:
                    continue
                key_index.append(k)
                g = Generator(env.up_names, seed=s, split=None if a.dev else "eval", **spec)
                cases.append((p, c, s))
                ub.append(g.sequence(T, dt))
                cmd.append(schedule_array(EV["velocity"][c], T, dt))
                steady.append(steady_mask(EV["velocity"][c], T, dt))
    ub, cmd = jp.array(np.stack(ub), jp.float32), jp.array(np.stack(cmd))
    up_idx, leg_idx = env._up_idx, env._leg_idx

    def episode(key, ub_seq, cmd_seq, from_rest):
        st = env.reset_from_rest(key, from_rest)          # from_rest False -> exactly reset(key)

        def body(st, x):
            u, c = x
            info = dict(st.info)
            info["ub_target"], info["command"] = u, c
            st = st.replace(info=info)
            st = env.step(st, policy(st.obs["state"]))
            q = st.data.qpos[7:]
            out = dict(done=st.done, xy=st.data.qpos[0:2], lin=env.get_local_linvel(st.data, "pelvis"),
                       wz=env.get_gyro(st.data, "pelvis")[2], ub_err=q[up_idx] - u,
                       up_tgt_ok=jp.all(jp.abs(st.info["motor_targets"][up_idx] - u) < 1e-5))
            return st, out
        _, out = jax.lax.scan(body, st, (ub_seq, cmd_seq))
        return out

    keys = jax.random.split(jax.random.PRNGKey(1000), k + 1)[np.array(key_index)]
    from_rest = jp.array([a.stand_start == "rest" and c in ("stand", "dev_stand") for _, c, _ in cases])
    out = jax.jit(jax.vmap(episode))(keys, ub, cmd, from_rest)
    out = {k: np.asarray(v) for k, v in out.items()}
    steady = np.stack(steady)
    res = []
    for i, (p, c, s) in enumerate(cases):
        d = out["done"][i] > 0
        fell = bool(d.any())
        end = int(np.argmax(d)) if fell else T
        m = steady[i][:end]
        c_arr = np.asarray(cmd[i])[:end]
        ev = np.stack([out["lin"][i][:end, 0] - c_arr[:, 0], out["lin"][i][:end, 1] - c_arr[:, 1],
                       out["wz"][i][:end] - c_arr[:, 2]], 1)[m]
        res.append({"profile": p, "command": c, "seed": s, "fell": fell, "t_end": end * dt,
                    "sq_err": (ev ** 2).sum(0).tolist(), "n": int(m.sum()),
                    "drift_m": float(np.linalg.norm(out["xy"][i][end - 1] - out["xy"][i][0])),
                    # INFORMATION ONLY (INC-0054; the check above is unchanged): drift after the first 2 s, i.e.
                    # without the recovery from the reset's random base velocity (Playground reset: U(-0.5, 0.5) m/s)
                    "drift_after_2s_m": float(np.linalg.norm(out["xy"][i][end - 1] - out["xy"][i][min(end - 1, int(2.0 / dt))])),
                    "ub_rms": float(np.sqrt(np.mean(out["ub_err"][i][:end] ** 2))),
                    "policy_never_drove_upper_body": bool(out["up_tgt_ok"][i][:end].all())})
    th = TH["upper_body_disturbance"]
    moving = [r for r in res if r["command"] not in ("stand", "dev_stand") and r["n"] > 0]
    n = sum(r["n"] for r in moving)
    rms = np.sqrt(np.sum([r["sq_err"] for r in moving], 0) / max(n, 1)) if moving else [None] * 3
    falls = sum(r["fell"] for r in res)
    stand = [r for r in res if r["command"] in ("stand", "dev_stand")]
    checks = {
        "nominal_falls_upper_body_moving": (falls <= th["nominal_max_falls"], f"{falls}/{len(res)}"),
        "vx_rms": (rms[0] is not None and rms[0] <= th["vx_rms_max_m_s"], rms[0]),
        "vy_rms": (rms[1] is not None and rms[1] <= th["vy_rms_max_m_s"], rms[1]),
        "wz_rms": (rms[2] is not None and rms[2] <= th["wz_rms_max_rad_s"], rms[2]),
        "stand_drift": (bool(stand) and max(r["drift_m"] for r in stand) <= th["stand_drift_max_m"],
                        max((r["drift_m"] for r in stand), default=None)),
        "upper_body_copy_tracking": (max(r["ub_rms"] for r in res) <= th["upper_body_tracking_rms_max_rad"],
                                     max(r["ub_rms"] for r in res)),
        "policy_never_drives_upper_body": (all(r["policy_never_drove_upper_body"] for r in res), None),
    }
    full = a.episodes >= th["episodes_per_profile"] and a.episode_s >= TH["sim"]["episode_s"]
    not_run = ["randomised falls (DR + pushes)", "stop test", "cmu_upper_body profile (needs local CMU clips)"]
    ok = all(v[0] for v in checks.values())
    verdict = "FAIL" if not ok else ("PASS (nominal part)" if full else "PARTIAL-PASS (reduced episodes / length)")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump({"policy": a.policy, "stand_start": a.stand_start, "checks": {k: {"pass": v[0], "value": v[1]} for k, v in checks.items()},
               "not_run": not_run, "verdict": verdict, "episodes": res}, open(Path(a.out) / "result.json", "w"),
              indent=1, default=float)
    for k, v in checks.items():
        print(f"{'PASS' if v[0] else 'FAIL'} {k}: {v[1]}")
    print("NOT RUN:", "; ".join(not_run))
    if a.dev:
        verdict = "DEV " + verdict + " (DEV set: tuning only, never a result)"
    by = {}
    for r in res:                                   # where the failures come from (profile / command breakdown)
        k = (r["profile"], r["command"])
        by.setdefault(k, []).append(r)
    rows = []
    for (p, c), rs in sorted(by.items()):
        n = sum(r["n"] for r in rs)
        sq = np.sum([r["sq_err"] for r in rs], 0) / max(n, 1) if n else [float("nan")] * 3
        rows.append({"profile": p, "command": c, "falls": sum(r["fell"] for r in rs), "n": len(rs),
                     "rms": np.sqrt(sq).round(3).tolist(), "drift_max": round(max(r["drift_m"] for r in rs), 3),
                     "drift_after_2s_max": round(max(r["drift_after_2s_m"] for r in rs), 3),
                     "ub_rms_max": round(max(r["ub_rms"] for r in rs), 3)})
    json.dump(rows, open(Path(a.out) / "breakdown.json", "w"), indent=1)
    print(f"rl_eval_stage1 ({verdict})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
