#!/usr/bin/env python3
"""Version A MOCK LIVE SESSION (thresholds pre-registered: src/humanoid_rl/eval/live_mock_thresholds.yaml). In-process
loop of the live nodes: reference -> LivePolicyLoop (policy node) -> RLGate (safety node, safety.yaml) -> MujocoSim
(sim node, the training env's exported model). The operator is STOOD IN for by DEV mocap clips (no recorded landmark
session exists): NOT tested here: webcam / MediaPipe / retarget, ROS transport, Gazebo. CPU only, nice 19, under the lock.
  CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu nice -n 19 .venv-train/bin/python scripts/mock_live_session.py OUT_DIR \
      --policy P.json --defaults src/humanoid_rl/config/live_defaults_v4a.json --model rl_runs/live/g1_v4a.mjb \
      --bank rl_runs/stage2_banks_v4a/stage2_v4a/banks/dev.npz"""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("humanoid_rl", "humanoid_common", "humanoid_safety", "humanoid_teleop")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--policy", required=True)
    ap.add_argument("--defaults", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--segments", type=int, default=40)
    ap.add_argument("--stop-segments", type=int, default=10)
    a = ap.parse_args()
    from humanoid_common.kinematics import URDFModel
    from humanoid_common.paths import G1PL_URDF
    from humanoid_rl.live.mock_session import check, run_segment
    from humanoid_rl.runtime.live_obs import LiveObsBuilder, RefFrame
    from humanoid_rl.runtime.mujoco_sim import MujocoSim
    from humanoid_rl.runtime.obs_layout import STOCK_G1_JOINTS
    from humanoid_rl.runtime.stage2_policy import LivePolicyLoop, Stage2Policy
    from humanoid_rl.stage2.reference import CATEGORIES, MotionBank, categories_of_dev, load_dev_set, ramp_s_for
    from humanoid_safety.config import load_safety_config
    from humanoid_safety.rl_gate import RLGate, rl_limits

    TH = yaml.safe_load((ROOT / "src/humanoid_rl/eval/live_mock_thresholds.yaml").read_text())
    names = list(STOCK_G1_JOINTS)
    d = json.loads(Path(a.defaults).read_text())
    assert d["joints"] == names
    default, lo, hi = (np.asarray(d[k], float) for k in ("default_pose", "lo", "hi"))
    lim, caps = rl_limits(load_safety_config(), URDFModel(G1PL_URDF), names)
    cap_arr = np.array([caps[n] for n in names])
    tr_lim = {n: (lo[i], hi[i]) for i, n in enumerate(names)}
    inf = {n: np.inf for n in names}
    policy = Stage2Policy.from_json(a.policy, default, lo, hi)
    sim = MujocoSim.from_mjb(a.model, ctrl_dt=0.02)
    bank = MotionBank.load(a.bank)
    dt = float(bank.dt)

    by = defaultdict(list)
    for k in range(len(bank.ids)):
        by[int(bank.category[k])].append(k)
    order, i = [], 0
    while len(order) < min(a.segments, len(bank.ids)):
        for c in sorted(by):
            if i < len(by[c]) and len(order) < a.segments:
                order.append(by[c][i])
        i += 1

    def frames(k):
        return [RefFrame(q=np.asarray(bank.joints[k, t], float), root_vel=np.asarray(bank.root_vel[k, t], float),
                         height=float(bank.height[k, t]), yaw_rate=float(bank.yaw_rate[k, t])) for t in range(int(bank.length[k]))]

    def go(fr, ramp_s, gated, **kw):
        sim.reset()
        loop = LivePolicyLoop(policy, LiveObsBuilder(default, dt=dt, ramp_s=ramp_s, gait_freq=d["gait_freq"]))
        gate = RLGate(lim, caps, 1.0 / dt, 0.3) if gated else RLGate(tr_lim, inf, 1.0 / dt, 0.3)
        return run_segment(sim, loop, gate, names, fr, lim, caps, rate_hz=1.0 / dt, **kw)

    dev = load_dev_set()
    per, comp = [], {"gated": defaultdict(list), "ungated": defaultdict(list)}
    viol, lat = 0, []
    for j, k in enumerate(order):
        fr = frames(k)
        rs = ramp_s_for(fr[0].q, default, cap_arr)
        row = {"id": str(bank.ids[k]), "category": CATEGORIES[int(bank.category[k])], "n_ref": len(fr)}
        for cond in ("gated", "ungated"):
            o = go(fr, rs, cond == "gated")
            row[cond] = {"completion": o.completion, "fell": o.fell, "gate": o.gate_counts, "violations": o.violations}
            for c in categories_of_dev(dev, str(bank.ids[k]).split("#")[0]):
                comp[cond][c].append(o.completion)
            if cond == "gated":
                viol += o.violations
                lat += o.lat_ms
        per.append(row)
        print(f"[{j + 1}/{len(order)}] {row['id']} {row['category']}: gated {row['gated']['completion']:.2f} "
              f"ungated {row['ungated']['completion']:.2f} viol {row['gated']['violations']}", flush=True)
    gated = {c: float(np.mean(v)) for c, v in comp["gated"].items()}
    ungated = {c: float(np.mean(v)) for c, v in comp["ungated"].items()}

    o = go([], 0.5, True, n_steps=int(round(20.0 / dt)))
    viol += o.violations
    lat += o.lat_ms
    xy = [p for p in o.xy if p is not None]
    stand = (int(o.fell), float(np.linalg.norm(xy[-1] - xy[0])) if xy else float("nan"))
    stand_pose = np.mean(np.asarray(o.qs[-int(round(1.0 / dt)):]), axis=0)     # the policy's own stand pose (settle ref)
    print("stand 20 s:", stand, flush=True)
    M = TH["mock_session"]
    assert M["stop_settle_reference"] == "policy_stand_pose_dev_stand_20s_last_1s"

    stops = []
    for k in order[:a.stop_segments]:
        fr = frames(k)
        s = go(fr, ramp_s_for(fr[0].q, default, cap_arr), True, n_steps=100 + 150, stop_at=100, default=stand_pose,
               still_qd=M["stop_settle_still_qd_max_rad_s"])
        viol += s.violations
        lat += s.lat_ms
        stops.append(s)
        print(f"stop {bank.ids[k]}: fell {s.fell} settle {s.settle_s} track_after {s.track_after_stop}", flush=True)

    r = check(TH["mock_session"], gated, ungated, stand, stops, lat, viol)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"verdict": r.pop("verdict"), "checks": r, "completion": {"gated": gated, "ungated": ungated},
           "policy": a.policy, "policy_sha256": hashlib.sha256(Path(a.policy).read_bytes()).hexdigest(),
           "model": a.model, "bank": a.bank, "segments": [str(bank.ids[k]) for k in order],
           "stops": [{"fell": s.fell, "settle_s": s.settle_s, "track_after_stop": s.track_after_stop,
                      "gate": s.gate_counts,
                      "end_dev_from_stand_pose_rad": float(np.abs(s.qs[-1] - stand_pose).max()) if s.qs else None}
                     for s in stops],
           "stand_pose": {n: float(v) for n, v in zip(names, stand_pose)},
           "stand_pose_vs_default_max_rad": float(np.abs(stand_pose - default).max()),
           "per_segment": per,
           "not_tested": ["webcam / MediaPipe / retarget front end (DEV mocap stands in for the operator)",
                          "ROS transport and timing", "Gazebo display", "noise / pushes"]}
    (out / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"verdict": res["verdict"], "checks": r}, indent=1, default=float))


if __name__ == "__main__":
    main()
