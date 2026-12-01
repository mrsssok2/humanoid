#!/usr/bin/env python3
"""Per-step diagnostic replay of a STAGE-1 legs-only policy (CPU is fine; no training, never judges a result).

    python scripts/rl_diag_stage1.py OUT.npz --policy CKPT/export/policy.json --variant v2 --suite turn|stand

Runs a fixed diagnostic suite in the same env + external upper-body drive as scripts/rl_eval_stage1.py and logs every
control step: pelvis gyro wz (the signal both the training reward and the eval use), heading, base xy, local base
velocity, foot sites + floor contacts, whole-body CoM, leg actions, done. `analyse()` turns that into the numbers of
the INC-0052 / INC-0053 root-cause analysis (bias vs oscillation, PSD bands, achieved vs commanded yaw rate,
CoM / support / foot slip / stepping during the arms-wide stand).
Suites
  turn : wz command sweep (vx = 0) with the upper body held; vx 0.3 + wz +-0.4; straight walk (wz = 0);
         wz 0.4 under every DEV upper-body profile (does arm motion cause it?)
  stand: zero command 20 s under every DEV profile (arms-wide included), 5 seeds each
  devstand: the EXACT 28 dev_stand episodes of `rl_eval_stage1.py --dev` (same seeds, same per-episode PRNG keys)
  sweep : wz sweep 0.2 .. 1.0 (vx = 0, arms held), one seed, with every scaled reward term logged (what holds turning back)
Every suite also logs the env's scaled reward terms (state.metrics["reward/*"]).
v5 gate (plan section 19; both OFF by default, a plain replay is unchanged):
  --action-ema BETA     P2: post-hoc first-order low-pass of the leg actions (no retraining): applied = beta x
                        applied_prev + (1 - beta) x raw; the env steps (and the obs' last action) see the APPLIED one.
                        `act` logs the raw policy output, `act_applied` what reached the motors.
  --solver-iterations N P1: MuJoCo constraint-solver iterations (Playground's G1 XML: 3) - is the fast yaw wobble
                        solver / contact jitter?
  --upper-body-hold     (off by default) the same cases with the upper body held at its default pose instead of the
                        DEV profile (tags get " held"): does the fast yaw wobble come from the arm motion?
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_rl", "humanoid_common", "humanoid_safety", "humanoid_teleop")]
from humanoid_rl.train.variants import VARIANTS  # noqa: E402
DEVSET = yaml.safe_load(open(ROOT / "src/humanoid_rl/eval/dev_stage1.yaml"))
WZ_SWEEP = [-1.0, -0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8, 1.0]
SETTLE_S = 2.0                     # as rl_eval_stage1 / the thresholds: steady = from 2 s after a command change


def suite_cases(name):
    """[(tag, profile_spec, command_rows, seed, episode_s)]  (DEV seeds 500.., never the held-out >= 1000)."""
    hold = {"kind": "hold_default"}
    out = []
    if name == "turn":
        for wz in WZ_SWEEP:
            for s in (500, 501, 502):
                out.append((f"sweep wz={wz:+.1f}", hold, [[0, 0, 0, 0], [2, 0.0, 0.0, wz]], s, 14.0))
        for wz in (-0.4, 0.4):
            for s in (500, 501, 502):
                out.append((f"walk0.3 wz={wz:+.1f}", hold, [[0, 0, 0, 0], [2, 0.3, 0.0, wz]], s, 14.0))
        for s in (500, 501, 502):
            out.append(("walk0.4 wz=+0.0", hold, [[0, 0, 0, 0], [2, 0.4, 0.0, 0.0]], s, 14.0))
        for p, spec in DEVSET["upper_body"].items():
            spec = dict(spec)
            seeds = spec.pop("seeds", None) or [500, 501, 502]
            for s in seeds[:3]:
                out.append((f"profile {p} wz=+0.4", spec, [[0, 0, 0, 0], [2, 0.0, 0.0, 0.4]], s, 14.0))
    elif name == "stand":
        for p, spec in DEVSET["upper_body"].items():
            spec = dict(spec)
            seeds = spec.pop("seeds", None) or [500, 501, 502, 503, 504]
            for s in seeds[:5]:
                out.append((f"stand {p}", spec, [[0, 0, 0, 0]], s, 20.0))
    elif name == "sweep":
        for wz in (0.2, 0.4, 0.6, 0.8, 1.0):
            out.append((f"sweep wz={wz:+.1f}", hold, [[0, 0, 0, 0], [2, 0.0, 0.0, wz]], 500, 14.0))
    elif name == "devstand":
        return dev_cases(commands=("dev_stand",))
    elif name == "devturn":                       # the DEV eval's turn episodes, exactly (key index, from-rest rule)
        return dev_cases(commands=("dev_turn", "dev_turn_walk"))
    elif name == "devall":                        # the WHOLE DEV eval (same batch as rl_eval_stage1 --dev): falls + turn + stand
        return dev_cases()
    elif name == "devfalls":                      # the (profile, command) blocks where v3 fell on DEV (INC-0057)
        return dev_cases(blocks=(("dev_random", "dev_turn_walk"), ("dev_reach_up", "dev_side")))
    else:
        raise SystemExit(f"unknown suite {name}")
    return out


def dev_cases(stand_only=False, commands=None, blocks=None):
    """The DEV eval's cases in ITS order (profiles x commands x seeds) with their index into the eval's key split and
    the eval's start rule (INC-0056: stand episodes from rest). Tags: 'devstand <profile>' (stand only) or
    'dev <profile> <command>'."""
    if stand_only:
        commands = ("dev_stand",)
    out, k = [], 0
    for p, spec in DEVSET["upper_body"].items():
        spec = dict(spec)
        seeds = spec.pop("seeds", None) or [500 + i for i in range(5)]
        for c, rows in DEVSET["velocity"].items():
            for s in seeds[:5]:
                if (commands is None or c in commands) and (blocks is None or (p, c) in blocks):
                    tag = f"devstand {p}" if commands == ("dev_stand",) else f"dev {p} {c}"
                    out.append((tag, spec, rows, s, 20.0, k, c == "dev_stand"))
                k += 1
    return out, k


def hold_upper_body(cases):
    """The same cases (commands, seeds, key indices, start rule) with the upper body held still."""
    n_keys = None
    if isinstance(cases, tuple):
        cases, n_keys = cases
    held = [(c[0] + " held", {"kind": "hold_default"}, *c[2:]) for c in cases]
    return held if n_keys is None else (held, n_keys)


def ema(prev, act, beta):
    """First-order low-pass (numpy or jax): beta = 0 returns act exactly."""
    return beta * prev + (1.0 - beta) * act


def set_solver_iterations(env, n):
    """Constraint-solver iterations of the env's MuJoCo + MJX model (None: keep the XML's)."""
    if n is None:
        return
    from mujoco import mjx
    env._mj_model.opt.iterations = int(n)
    env._mjx_model = mjx.put_model(env._mj_model, impl=env._config.impl)


def run(policy_path, variant, cases, action_ema=0.0, solver_iterations=None):
    n_keys = None
    if isinstance(cases, tuple):                      # devstand: (cases with key index, total keys of the DEV eval)
        cases, n_keys = cases
    import jax
    import jax.numpy as jp

    from humanoid_rl.disturbance import Generator
    from humanoid_rl.train.g1_legs_env import G1LegsJoystick, default_config
    from humanoid_rl import eval_stage1_core as ev       # schedule_array (moved from rl_eval_stage1.py, 2026-11-30)

    cfg = default_config(variant)
    cfg.upper_body["external"] = True
    cfg.push_config.enable = False
    env = G1LegsJoystick(config=cfg)
    set_solver_iterations(env, solver_iterations)
    dt = env.dt
    pol = json.load(open(policy_path))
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

    T = int(round(max(c[4] for c in cases) / dt))
    ub, cmd = [], []
    for tag, pspec, rows, s, *_ in cases:
        g = Generator(env.up_names, seed=s, split=None, **pspec)
        ub.append(g.sequence(T, dt))
        cmd.append(ev.schedule_array(rows, T, dt))
    ub, cmd = jp.array(np.stack(ub), jp.float32), jp.array(np.stack(cmd))
    feet, mjm = env._feet_site_id, env._mj_model
    cs = [mjm.sensor_adr[s] for s in env._feet_floor_found_sensor]
    # Playground's contact terminations (G1 joystick _get_termination): foot-foot, left foot-right shin, right foot-left shin
    ts = [mjm.sensor_adr[s] for s in (env._right_foot_left_foot_found_sensor, env._left_foot_right_shin_found_sensor,
                                      env._right_foot_left_shin_found_sensor)]
    rkeys = sorted(cfg.reward_config.scales.keys()) + (["stand_vel"] if "stand_vel" not in cfg.reward_config.scales else [])

    def episode(key, ub_seq, cmd_seq, from_rest):
        st = env.reset_from_rest(key, from_rest)            # False -> exactly reset(key)

        def body(carry, x):
            st, prev = carry
            u, c = x
            info = dict(st.info)
            info["ub_target"], info["command"] = u, c
            st = st.replace(info=info)
            act = policy(st.obs["state"])
            applied = ema(prev, act, action_ema) if action_ema else act
            st = env.step(st, applied)
            d = st.data
            q = d.qpos[3:7]
            yaw = jp.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
            out_step = dict(done=st.done, xy=d.qpos[0:2], yaw=yaw, lin=env.get_local_linvel(d, "pelvis"),
                            wz=env.get_gyro(d, "pelvis")[2], feet=d.site_xpos[feet],
                            contact=jp.array([d.sensordata[a] > 0 for a in cs]), com=d.subtree_com[0],
                            act=act, ub_err=d.qpos[7:][env._up_idx] - u, z=d.qpos[2],
                            up_z=1 - 2 * (q[1] ** 2 + q[2] ** 2),        # pelvis z-axis . world z (1 = upright)
                            qvel6=d.qvel[0:6], term=jp.array([d.sensordata[a] > 0 for a in ts]),
                            torso_gz=env.get_gravity(d, "torso")[-1], feet_y=d.site_xpos[feet][:, :2],
                            rew=jp.stack([st.metrics[f"reward/{k}"] for k in rkeys]), act_applied=applied)
            return (st, applied), out_step
        _, out = jax.lax.scan(body, (st, jp.zeros(len(env._leg_idx))), (ub_seq, cmd_seq))
        return out

    keys = jax.random.split(jax.random.PRNGKey(1000), n_keys or len(cases))   # = rl_eval_stage1's key split
    if n_keys:
        keys = keys[np.array([c[5] for c in cases])]
    fr = jp.array([bool(c[6]) if len(c) > 6 else False for c in cases])
    out = jax.jit(jax.vmap(episode))(keys, ub, cmd, fr)
    out = {k: np.asarray(v) for k, v in out.items()}
    out["cmd"], out["dt"] = np.asarray(cmd), np.array(dt)
    out["tags"] = np.array([c[0] for c in cases])
    out["seeds"] = np.array([c[3] for c in cases])
    out["T_case"] = np.array([int(round(c[4] / dt)) for c in cases])
    out["reward_keys"] = np.array(rkeys)
    out["action_ema"], out["solver_iterations"] = np.array(action_ema), np.array(solver_iterations or -1)
    return out


# ---------------------------------------------------------------------------------------------- analysis (numpy only)
def band_fractions(e, dt, edges=(0.5, 1.0, 3.2)):
    """Fraction of the (mean-removed) error power below / between / above the edges [Hz]."""
    e = e - e.mean()
    p = np.abs(np.fft.rfft(e)) ** 2
    f = np.fft.rfftfreq(len(e), dt)
    tot = p[1:].sum() or 1.0
    b = [0.0] + list(edges) + [np.inf]
    return [float(p[(f >= lo) & (f < hi) & (f > 0)].sum() / tot) for lo, hi in zip(b[:-1], b[1:])]


def peak_hz(e, dt):
    e = e - e.mean()
    p = np.abs(np.fft.rfft(e)) ** 2
    f = np.fft.rfftfreq(len(e), dt)
    return float(f[1:][np.argmax(p[1:])])


def analyse_turn(d):
    dt = float(d["dt"])
    rows = {}
    for i, tag in enumerate(d["tags"]):
        T = int(d["T_case"][i])
        done = d["done"][i][:T] > 0
        end = int(np.argmax(done)) if done.any() else T
        s0 = int(round((2.0 + SETTLE_S) / dt))
        if end <= s0 + 50:
            rows.setdefault(str(tag), []).append(dict(fell=True))
            continue
        wz_c = float(d["cmd"][i][s0, 2])
        wz = d["wz"][i][s0:end]
        e = wz - wz_c
        yaw = np.unwrap(d["yaw"][i][s0:end])
        rows.setdefault(str(tag), []).append(dict(
            fell=bool(done.any()), wz_cmd=wz_c, rms=float(np.sqrt(np.mean(e ** 2))), bias=float(e.mean()),
            osc=float(e.std()), heading_rate=float((yaw[-1] - yaw[0]) / ((len(yaw) - 1) * dt)),
            bands=band_fractions(e, dt), peak_hz=peak_hz(e, dt),
            act_jump=float(np.mean(np.abs(np.diff(d["act"][i][s0:end], axis=0)) > 0.5)),
            vx=float(d["lin"][i][s0:end, 0].mean())))
    res = {}
    for tag, rs in rows.items():
        ok = [r for r in rs if not r.get("fell") or "rms" in r]
        if not ok:
            res[tag] = dict(fell=len(rs))
            continue
        m = lambda k: float(np.mean([r[k] for r in ok]))
        res[tag] = dict(n=len(rs), falls=sum(r.get("fell", False) for r in rs), wz_cmd=ok[0]["wz_cmd"],
                        rms=float(np.sqrt(np.mean([r["rms"] ** 2 for r in ok]))), bias=m("bias"), osc=m("osc"),
                        heading_rate=m("heading_rate"), peak_hz=m("peak_hz"), act_jump=m("act_jump"), vx=m("vx"),
                        bands=np.mean([r["bands"] for r in ok], 0).round(3).tolist())
    return res


def reward_terms(d):
    """Mean scaled reward term per case over the steady part (from 4 s): which terms change with the turn rate."""
    s0 = int(round(4.0 / float(d["dt"])))
    return {str(t): {str(k): round(float(d["rew"][i][s0:, j].mean()), 4) for j, k in enumerate(d["reward_keys"])}
            for i, t in enumerate(d["tags"])}


def analyse_stand(d):
    """Arms-wide (and every other) stand: when the drift happens, stepping, foot slip, CoM vs the support."""
    dt = float(d["dt"])
    res = {}
    for i, tag in enumerate(d["tags"]):
        T = int(d["T_case"][i])
        done = d["done"][i][:T] > 0
        end = int(np.argmax(done)) if done.any() else T
        xy, feet, con, com = d["xy"][i][:end], d["feet"][i][:end], d["contact"][i][:end], d["com"][i][:end]
        drift = np.linalg.norm(xy - xy[0], axis=1)
        mid = feet[:, :, :2].mean(1)
        com_off = com[:, :2] - mid                                       # CoM vs mid-feet, world frame
        yaw = d["yaw"][i][:end]
        c, s_ = np.cos(-yaw), np.sin(-yaw)
        com_off_l = np.stack([c * com_off[:, 0] - s_ * com_off[:, 1], s_ * com_off[:, 0] + c * com_off[:, 1]], 1)
        fv = np.linalg.norm(np.diff(feet[:, :, :2], axis=0), axis=2) / dt     # horizontal foot speed
        both = con[1:] & con[:-1]
        slip = float(np.sum(fv * both) * dt)                             # foot travel while it stays in contact [m]
        lift = float(np.sum(fv * ~both) * dt)                            # foot travel in the air (= stepping) [m]
        touchdowns = int(np.sum(con[1:] & ~con[:-1]))
        foot_disp = float(np.max(np.linalg.norm(feet[-1, :, :2] - feet[0, :, :2], axis=1)))
        t_half = float(np.argmax(drift >= 0.5 * drift[-1]) * dt) if drift[-1] > 1e-3 else 0.0
        k2 = min(len(xy) - 1, int(round(2.0 / dt)))
        r = dict(seed=int(d["seeds"][i]), drift=float(drift[-1]), t_half_drift=t_half,
                 drift_before_2s=float(drift[k2]), drift_after_2s=float(np.linalg.norm(xy[-1] - xy[k2])),
                 drift_0_4s=float(drift[min(len(drift) - 1, int(4 / dt))]),
                 touchdowns=touchdowns, foot_travel_contact=slip, foot_travel_air=lift, foot_disp=foot_disp,
                 com_off_mean=com_off_l[int(4 / dt):].mean(0).round(3).tolist(),
                 com_off_max=float(np.abs(com_off_l[int(4 / dt):]).max()),
                 yaw_change=float(np.unwrap(yaw)[-1] - yaw[0]), fell=bool(done.any()),
                 ub_rms=float(np.sqrt(np.mean(d["ub_err"][i][:end] ** 2))))
        res.setdefault(str(tag), []).append(r)
    return res


def subset(d, idx):
    per_case = {"done", "xy", "yaw", "lin", "wz", "feet", "contact", "com", "act", "ub_err", "z", "up_z", "qvel6", "term",
                "torso_gz", "feet_y", "rew", "cmd", "tags", "seeds", "T_case"}
    return {k: (v[idx] if k in per_case else v) for k, v in d.items()}


def analyse_devall(d):
    """The whole DEV batch: every fall (analyse_falls), the turn episodes (analyse_turn on dev_turn / dev_turn_walk, by
    command and profile) and the stand episodes (analyse_stand)."""
    tags = [str(t) for t in d["tags"]]
    done_any = np.array([(d["done"][i][:int(d["T_case"][i])] > 0).any() for i in range(len(tags))])
    turn = [i for i, t in enumerate(tags) if t.split()[2] in ("dev_turn", "dev_turn_walk")]
    stand = [i for i, t in enumerate(tags) if t.split()[2] == "dev_stand"]
    return {"falls": analyse_falls(subset(d, np.where(done_any)[0])) if done_any.any() else {},
            "turn": analyse_turn(subset(d, np.array(turn))), "stand": analyse_stand(subset(d, np.array(stand)))}


def analyse_falls(d):
    """Every episode of the replayed blocks; for a fall: when, how (height / tilt / feet before it), what the upper
    body and the command did, the reset's initial base velocity, and action saturation."""
    dt = float(d["dt"])
    res = {}
    for i, tag in enumerate(d["tags"]):
        T = int(d["T_case"][i])
        done = d["done"][i][:T] > 0
        end = int(np.argmax(done)) if done.any() else T
        r = dict(seed=int(d["seeds"][i]), fell=bool(done.any()), t_end=end * dt,
                 v0_lin=d["qvel6"][i][0, 0:3].round(3).tolist(), v0_ang=d["qvel6"][i][0, 3:6].round(3).tolist(),
                 z_min=float(d["z"][i][:end].min()), up_z_min=float(d["up_z"][i][:end].min()))
        if done.any():
            w = slice(max(0, end - int(1.0 / dt)), end)                # the last second before the fall
            k = np.arange(max(0, end - int(1.0 / dt)), end, max(1, int(0.1 / dt)))
            r.update(cmd_at_fall=d["cmd"][i][end - 1].round(2).tolist(),
                     z_last_s=d["z"][i][k].round(3).tolist(), up_z_last_s=d["up_z"][i][k].round(3).tolist(),
                     contacts_last_s=d["contact"][i][k].astype(int).tolist(),
                     wz_last_s=d["wz"][i][k].round(2).tolist(), lin_last_s=d["lin"][i][k].round(2).tolist(),
                     ub_err_max_last_s=float(np.abs(d["ub_err"][i][w]).max()),
                     act_sat_last_s=float(np.mean(np.abs(d["act"][i][w]) > 0.95)),
                     touchdowns_last_s=int(np.sum(d["contact"][i][w][1:] & ~d["contact"][i][w][:-1])),
                     # which termination fired at the last step: torso upside down, or a leg-leg contact
                     term_at_end=dict(torso_gravity_z=float(d["torso_gz"][i][end]),
                                      foot_foot=bool(d["term"][i][end][0]), lfoot_rshin=bool(d["term"][i][end][1]),
                                      rfoot_lshin=bool(d["term"][i][end][2])),
                     feet_dist_min_last_s=float(np.linalg.norm(d["feet_y"][i][w][:, 0] - d["feet_y"][i][w][:, 1], axis=1).min()))
        res.setdefault(str(tag), []).append(r)
    return res


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--policy", required=True)
    ap.add_argument("--variant", default="v2", choices=VARIANTS)
    ap.add_argument("--suite", default="turn", choices=["turn", "stand", "devstand", "sweep", "devturn", "devfalls", "devall"])
    ap.add_argument("--action-ema", type=float, default=0.0, help="P2: low-pass beta in [0, 1) (0 = off)")
    ap.add_argument("--solver-iterations", type=int, default=None, help="P1: solver iterations (default: the XML's 3)")
    ap.add_argument("--upper-body-hold", action="store_true", help="same cases, upper body held still (default off)")
    a = ap.parse_args(argv)
    if not 0.0 <= a.action_ema < 1.0:
        ap.error("--action-ema must be in [0, 1)")
    if a.solver_iterations is not None and a.solver_iterations < 1:
        ap.error("--solver-iterations must be >= 1")
    return a


def main():
    a = parse_args()
    cases = suite_cases(a.suite)
    if a.upper_body_hold:
        cases = hold_upper_body(cases)
    d = run(a.policy, a.variant, cases, action_ema=a.action_ema, solver_iterations=a.solver_iterations)
    np.savez_compressed(a.out, **d)
    if a.suite == "devall":
        res = analyse_devall(d)
    else:
        res = analyse_turn(d) if a.suite in ("turn", "sweep", "devturn") else \
            analyse_falls(d) if a.suite == "devfalls" else analyse_stand(d)
    if a.suite == "sweep":
        res = {"tracking": res, "reward_terms_steady_mean": reward_terms(d)}
    Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()
