"""Stage-1 evaluation core, shared by scripts/rl_eval_stage1.py (DEV / held-out eval of an exported policy) and the
in-training QUICK DEV PROBE (rl_train_stage1.py --probe: a fixed DEV subset run on every checkpoint, early stop).

Moved out of rl_eval_stage1.py on 2026-11-30 without changing what it computes (checked: identical result.json on a DEV
slice before / after). Episode definition: every (upper-body profile x velocity command x seed) is one episode, batched
(vmap + lax.scan); upper body external (the profile sequence), pushes / DR off; stand episodes start FROM REST
(INC-0056) unless stand_start="random"; every case keeps its key from the FULL case list (key_index), so any subset
replays exactly the same episodes as the full eval.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
STAND = ("stand", "dev_stand")
# QUICK DEV PROBE subset (DEV set only, never held-out): the profiles / commands where v1-v3 failed (falls, turn,
# stand drift), full episode length, 2 seeds each -> 24 of the 196 DEV episodes, same keys as the full DEV eval.
PROBE = dict(profiles=("dev_none", "dev_random", "dev_arms_side_hold"),
             commands=("dev_stand", "dev_turn", "dev_turn_walk", "dev_fwd"), episodes=2)


def load_sets(dev: bool):
    th = yaml.safe_load(open(ROOT / "docs/rl_phase2_thresholds.yaml"))
    ev = yaml.safe_load(open(ROOT / ("src/humanoid_rl/eval/dev_stage1.yaml" if dev else
                                     "src/humanoid_rl/eval/eval_commands.yaml")))
    return th, ev


def eval_env(variant: str):
    from humanoid_rl.train.g1_legs_env import G1LegsJoystick, default_config
    cfg = default_config(variant)
    cfg.upper_body["external"] = True
    cfg.push_config.enable = False
    return G1LegsJoystick(config=cfg)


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


def build_cases(env, ev, dev, episodes, episode_s, profiles, commands, stand_start="rest"):
    """Cases in the FULL yaml order; returns a batch dict (numpy) + case list. profiles / commands: iterables."""
    import jax
    from humanoid_rl.disturbance import Generator
    dt, T = env.dt, int(round(episode_s / env.dt))
    cases, ub, cmd, steady, key_index = [], [], [], [], []
    want_p, want_c = set(profiles), set(commands)
    k = -1
    for p in ev["upper_body"]:                       # FULL order (default profiles x all commands x seeds) -> key index
        spec = dict(ev["upper_body"][p])
        if spec["kind"] == "clips" and p not in want_p:
            continue
        seeds = spec.pop("seeds", None) or [(500 if dev else 1000) + i for i in range(episodes)]
        for c in ev["velocity"]:
            for s in seeds[:episodes]:
                k += 1
                if p not in want_p or c not in want_c:
                    continue
                key_index.append(k)
                g = Generator(env.up_names, seed=s, split=None if dev else "eval", **spec)
                cases.append((p, c, s))
                ub.append(g.sequence(T, dt))
                cmd.append(schedule_array(ev["velocity"][c], T, dt))
                steady.append(steady_mask(ev["velocity"][c], T, dt))
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(1000), k + 1))[np.array(key_index)]
    from_rest = np.array([stand_start == "rest" and c in STAND for _, c, _ in cases])
    return dict(cases=cases, keys=keys, ub=np.stack(ub).astype(np.float32), cmd=np.stack(cmd),
                steady=np.stack(steady), from_rest=from_rest, T=T, dt=dt)


def make_episode(env, act):
    """episode(key, ub_seq, cmd_seq, from_rest) -> per-step outputs; act(obs_dict) -> action."""
    import jax
    import jax.numpy as jp
    up_idx = env._up_idx

    def episode(key, ub_seq, cmd_seq, from_rest):
        st = env.reset_from_rest(key, from_rest)          # from_rest False -> exactly reset(key)

        def body(st, x):
            u, c = x
            info = dict(st.info)
            info["ub_target"], info["command"] = u, c
            st = st.replace(info=info)
            st = env.step(st, act(st.obs))
            q = st.data.qpos[7:]
            out = dict(done=st.done, xy=st.data.qpos[0:2], lin=env.get_local_linvel(st.data, "pelvis"),
                       wz=env.get_gyro(st.data, "pelvis")[2], ub_err=q[up_idx] - u,
                       up_tgt_ok=jp.all(jp.abs(st.info["motor_targets"][up_idx] - u) < 1e-5))
            return st, out
        _, out = jax.lax.scan(body, st, (ub_seq, cmd_seq))
        return out
    return episode


def mlp_act(pol):
    """act(obs_dict) for an exported policy.json (same maths as runtime/mlp.py)."""
    import jax
    import jax.numpy as jp
    Ws = [jp.array(w, jp.float32) for w in pol["weights"]]
    Bs = [jp.array(b, jp.float32) for b in pol["biases"]]
    mean, std = jp.array(pol["obs_mean"], jp.float32), jp.array(pol["obs_std"], jp.float32)

    def act(obs):
        h = (obs["state"] - mean) / std
        for k, (w, b) in enumerate(zip(Ws, Bs)):
            h = h @ w + b
            if k < len(Ws) - 1:
                h = h * jax.nn.sigmoid(h) if pol["activation"] in ("swish", "silu") else jax.nn.elu(h)
        return jp.tanh(h)
    return act


def score(out, batch, th):
    """Per-episode results + the pre-registered checks (thresholds from docs/rl_phase2_thresholds.yaml)."""
    out = {k: np.asarray(v) for k, v in out.items()}
    T, dt, cmd, steady = batch["T"], batch["dt"], batch["cmd"], batch["steady"]
    res = []
    for i, (p, c, s) in enumerate(batch["cases"]):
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
    t = th["upper_body_disturbance"]
    moving = [r for r in res if r["command"] not in STAND and r["n"] > 0]
    n = sum(r["n"] for r in moving)
    rms = np.sqrt(np.sum([r["sq_err"] for r in moving], 0) / max(n, 1)) if moving else [None] * 3
    falls = sum(r["fell"] for r in res)
    stand = [r for r in res if r["command"] in STAND]
    checks = {
        "nominal_falls_upper_body_moving": (falls <= t["nominal_max_falls"], f"{falls}/{len(res)}"),
        "vx_rms": (rms[0] is not None and rms[0] <= t["vx_rms_max_m_s"], rms[0]),
        "vy_rms": (rms[1] is not None and rms[1] <= t["vy_rms_max_m_s"], rms[1]),
        "wz_rms": (rms[2] is not None and rms[2] <= t["wz_rms_max_rad_s"], rms[2]),
        "stand_drift": (bool(stand) and max(r["drift_m"] for r in stand) <= t["stand_drift_max_m"],
                        max((r["drift_m"] for r in stand), default=None)),
        "upper_body_copy_tracking": (max(r["ub_rms"] for r in res) <= t["upper_body_tracking_rms_max_rad"],
                                     max(r["ub_rms"] for r in res)),
        "policy_never_drives_upper_body": (all(r["policy_never_drove_upper_body"] for r in res), None),
    }
    return res, checks


def breakdown(res):
    by = {}
    for r in res:                                   # where the failures come from (profile / command breakdown)
        by.setdefault((r["profile"], r["command"]), []).append(r)
    rows = []
    for (p, c), rs in sorted(by.items()):
        n = sum(r["n"] for r in rs)
        sq = np.sum([r["sq_err"] for r in rs], 0) / max(n, 1) if n else [float("nan")] * 3
        rows.append({"profile": p, "command": c, "falls": sum(r["fell"] for r in rs), "n": len(rs),
                     "rms": np.sqrt(sq).round(3).tolist(), "drift_max": round(max(r["drift_m"] for r in rs), 3),
                     "drift_after_2s_max": round(max(r["drift_after_2s_m"] for r in rs), 3),
                     "ub_rms_max": round(max(r["ub_rms"] for r in rs), 3)})
    return rows


# ---------------------------------------------------------------- quick DEV probe summary, ranking, early stop
def summary(checks):
    """Compact numbers of one eval / probe: falls (count), vx, vy, wz, drift, ub, n_fail (failed checks)."""
    f = int(str(checks["nominal_falls_upper_body_moving"][1]).split("/")[0])
    val = lambda k: None if checks[k][1] is None else round(float(checks[k][1]), 4)
    return dict(falls=f, vx=val("vx_rms"), vy=val("vy_rms"), wz=val("wz_rms"), drift=val("stand_drift"),
                ub=val("upper_body_copy_tracking"), n_fail=sum(not v[0] for v in checks.values()))


def rank_key(s, th):
    """Lower is better: fewest failed checks, then fewest falls, then the summed metric / threshold ratios."""
    t = th["upper_body_disturbance"]
    lim = dict(vx=t["vx_rms_max_m_s"], vy=t["vy_rms_max_m_s"], wz=t["wz_rms_max_rad_s"], drift=t["stand_drift_max_m"],
               ub=t["upper_body_tracking_rms_max_rad"])
    ratio = sum((s[k] if s[k] is not None else 10 * lim[k]) / lim[k] for k in lim)
    return (s["n_fail"], s["falls"], round(ratio, 6))


def early_stop(history, patience=3, wz_tol=0.02, drift_tol=0.05):
    """history: probe summaries in step order (history[0] = the warm-start / first checkpoint). A probe is WORSE when
    its falls exceed the fewest seen so far, or wz exceeds the best wz + wz_tol (rad/s), or stand drift exceeds the best
    drift + drift_tol (m). The tolerances absorb probe noise (24 episodes). Stop after `patience` consecutive worse
    probes. Returns (stop, reason)."""
    if len(history) <= patience:
        return False, ""
    bad = []
    for i in range(1, len(history)):
        prev = history[:i]
        h = history[i]
        why = []
        if h["falls"] > min(p["falls"] for p in prev):
            why.append(f"falls {h['falls']} > {min(p['falls'] for p in prev)}")
        bw = min(p["wz"] for p in prev if p["wz"] is not None) if any(p["wz"] is not None for p in prev) else None
        if bw is not None and h["wz"] is not None and h["wz"] > bw + wz_tol:
            why.append(f"wz {h['wz']:.3f} > best {bw:.3f} + {wz_tol}")
        bd = min(p["drift"] for p in prev if p["drift"] is not None) if any(p["drift"] is not None for p in prev) else None
        if bd is not None and h["drift"] is not None and h["drift"] > bd + drift_tol:
            why.append(f"drift {h['drift']:.3f} > best {bd:.3f} + {drift_tol}")
        bad.append(why)
    last = bad[-patience:]
    if len(last) == patience and all(last):
        return True, f"{patience} consecutive worse probes; last: " + "; ".join(last[-1])
    return False, ""
