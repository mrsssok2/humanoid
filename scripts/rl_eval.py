#!/usr/bin/env python3
"""RL phase 2 held-out evaluation on the G1+ MuJoCo CPU env (gravity ON; legs-only, 12 actions) against
docs/rl_phase2_thresholds.yaml. For STAGE-1 policies trained on the stock G1 use scripts/rl_eval_stage1.py.

    .venv/bin/python scripts/rl_eval.py OUT_DIR --policy policy.json      # exported actor (numpy-free runtime)
    .venv/bin/python scripts/rl_eval.py OUT_DIR --baseline stand           # zero action = hold the stand pose
    options: --episodes N (default: thresholds sim.episodes_per_command), --episode-s S, --commands a,b,...

Velocity part: every command schedule in src/humanoid_rl/eval/eval_commands.yaml x seeds, no domain randomisation
(nominal). Not implemented yet (reported as NOT RUN, never as PASS): domain-randomised + push episodes, stop test,
motion tracking on held-out mocap clips (needs a tracking policy and local retargeted clips).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_common", "humanoid_teleop", "humanoid_safety", "humanoid_rl")]
from humanoid_rl.env import EnvConfig, G1Env  # noqa: E402

TH = yaml.safe_load(open(ROOT / "docs/rl_phase2_thresholds.yaml"))
CMDS = yaml.safe_load(open(ROOT / "src/humanoid_rl/eval/eval_commands.yaml"))
SAFETY = yaml.safe_load(open(ROOT / "src/humanoid_safety/config/safety.yaml"))


def speed_cap(name):
    if any(k in name for k in ("hip", "knee", "ankle")):
        caps = SAFETY["legs"]["velocity_caps_rad_s"]
    else:
        caps = SAFETY["velocity_caps_rad_s"]
    for g, v in caps.items():
        if g in name:
            return float(v)
    return float(SAFETY["default_velocity_cap_rad_s"])


def cmd_at(schedule, t):
    c = schedule[0]
    for row in schedule:
        if t >= row[0]:
            c = row
    return np.array(c[1:4], float), c[0]


def run_episode(env, policy, schedule, seed, episode_s):
    obs = env.reset(seed=seed, cmd=schedule[0][1:4])
    caps = np.array([speed_cap(n) for n in env.names])
    prev = None
    err, n_frames, n_speed, n_out = [], 0, 0, 0
    meas_out = 0.0
    fell, t = False, 0.0
    while t < episode_s:
        cmd, t_change = cmd_at(schedule, t)
        env.cmd = cmd
        obs[6:9] = cmd
        obs, _, done, info = env.step(policy(obs))
        t = info["t"]
        tgt = np.array([env.last_targets[n] for n in env.names])
        n_out += int(np.any(tgt < env.lo - 1e-9) or np.any(tgt > env.hi + 1e-9))
        if prev is not None:
            n_speed += int(np.any(np.abs(tgt - prev) / env.cfg.ctrl_dt > caps))
        prev = tgt
        q = env.data.qpos[env.qadr]
        meas_out = max(meas_out, float(np.max(np.maximum(env.lo - q, q - env.hi))))
        n_frames += 1
        if t - t_change >= 2.0:
            _, lin, ang, _ = env.base_state()
            err.append([lin[0] - cmd[0], lin[1] - cmd[1], ang[2] - cmd[2]])
        if info["fallen"]:
            fell = True
            break
    e = np.array(err) if err else np.zeros((0, 3))
    rms = np.sqrt(np.mean(e ** 2, axis=0)).tolist() if len(e) else [None] * 3
    return {"seed": seed, "fell": fell, "t_end": t, "rms_vx_vy_wz": rms, "frames": n_frames,
            "target_out_frames": n_out, "speed_violation_frames": n_speed, "measured_over_limit_rad": max(meas_out, 0.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--policy")
    g.add_argument("--baseline", choices=["stand"])
    ap.add_argument("--episodes", type=int, default=TH["sim"]["episodes_per_command"])
    ap.add_argument("--episode-s", type=float, default=TH["sim"]["episode_s"])
    ap.add_argument("--commands", default=",".join(CMDS["velocity"]))
    a = ap.parse_args()
    env = G1Env(EnvConfig(episode_s=a.episode_s))
    if a.policy:
        from humanoid_rl.runtime.mlp import MLP
        net = MLP.from_json(a.policy)
        policy = lambda o: np.tanh(np.array(net(o.tolist())))  # noqa: E731
    else:
        policy = lambda o: np.zeros(12)  # noqa: E731  (legs-only design)
    eps = {c: [run_episode(env, policy, CMDS["velocity"][c], s, a.episode_s) for s in range(a.episodes)]
           for c in a.commands.split(",")}
    allep = [e for v in eps.values() for e in v]
    falls = sum(e["fell"] for e in allep)
    moving = [e for c, v in eps.items() if c != "stand" for e in v if e["rms_vx_vy_wz"][0] is not None]
    rms = (np.sqrt(np.mean([np.array(e["rms_vx_vy_wz"]) ** 2 for e in moving], axis=0)).tolist() if moving else [None] * 3)
    frames = sum(e["frames"] for e in allep)
    vt, li = TH["velocity_tracking"], TH["limits"]
    checks = {
        "nominal_falls": (falls <= TH["fall"]["nominal_max_falls"], f"{falls}/{len(allep)}"),
        "vx_rms": (rms[0] is not None and rms[0] <= vt["vx_rms_max_m_s"], rms[0]),
        "vy_rms": (rms[1] is not None and rms[1] <= vt["vy_rms_max_m_s"], rms[1]),
        "wz_rms": (rms[2] is not None and rms[2] <= vt["wz_rms_max_rad_s"], rms[2]),
        "targets_in_limits": (sum(e["target_out_frames"] for e in allep) <= li["target_outside_limits_frames_max"],
                              sum(e["target_out_frames"] for e in allep)),
        "measured_in_limits": (max(e["measured_over_limit_rad"] for e in allep) <= li["measured_outside_limits_tol_rad"],
                               max(e["measured_over_limit_rad"] for e in allep)),
        "speed_caps": (sum(e["speed_violation_frames"] for e in allep) / max(frames, 1) <= li["speed_violation_frame_fraction_max"],
                       sum(e["speed_violation_frames"] for e in allep) / max(frames, 1)),
    }
    not_run = ["randomised_falls (DR + pushes)", "stop", "upper-body profiles (G1+: after the port; stock G1: rl_eval_stage1.py)"]
    partial = a.episodes < TH["sim"]["episodes_per_command"] or a.episode_s < TH["sim"]["episode_s"] \
        or set(a.commands.split(",")) != set(CMDS["velocity"])
    verdict = "FAIL" if not all(v[0] for v in checks.values()) else ("PARTIAL-PASS (not the full eval)" if partial
                                                                       else "PASS (velocity part only)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"policy": a.policy or f"baseline:{a.baseline}", "episodes": a.episodes, "episode_s": a.episode_s,
           "checks": {k: {"pass": v[0], "value": v[1]} for k, v in checks.items()}, "not_run": not_run,
           "verdict": verdict, "per_command": eps}
    (out / "result.json").write_text(json.dumps(res, indent=1, default=float))
    for k, v in checks.items():
        print(f"{'PASS' if v[0] else 'FAIL'} {k}: {v[1]}")
    print("NOT RUN:", "; ".join(not_run))
    print(f"rl_eval ({verdict})")
    return 0 if verdict.startswith("PASS") else 1


if __name__ == "__main__":
    sys.exit(main())
