"""Build a stage-2 MotionBank from retargeted clips (numpy + MuJoCo CPU; no jax).

clip (humanoid_common Clip from mocap.retarget_clip.bvh_to_clip: G1+ joint names + base_x/y/z/roll/yaw)
  -> joint order of the TARGET model (stock G1: 29 names)            missing joints: error
  -> slowed under the safety.yaml caps (min_time_scale), resampled at dt
  -> small hops: dropped if the pelvis rises > 0.10 m (hop_ok)
  -> cut into segments of <= max_s (each segment starts from the standing pose via the env's ramp-in)
  -> root velocity in the root frame, yaw rate, height rel. to the first frame, key bodies (pelvis frame, MuJoCo FK)
"""
from __future__ import annotations

import mujoco
import numpy as np

from ..mocap.retarget_clip import min_time_scale
from .reference import CATEGORIES, KEY_BODIES, MotionBank, hop_ok


def resample(clip, names, dt):
    s = min_time_scale(clip)
    t_new = np.arange(0.0, clip.times[-1] * s + 1e-9, dt)
    col = {n: clip.joint_names.index(n) for n in clip.joint_names}
    missing = [n for n in names if n not in col]
    if missing:
        raise ValueError(f"clip lacks joints {missing}")
    q = np.stack([np.interp(t_new, clip.times * s, clip.positions[:, col[n]]) for n in names], 1)
    base = {k: np.interp(t_new, clip.times * s, clip.positions[:, col[k]]) for k in
            ("base_x", "base_y", "base_z", "base_yaw")}
    return t_new, q, base, s


def root_signals(base, dt):
    yaw = np.unwrap(base["base_yaw"])
    vx_w, vy_w = np.gradient(base["base_x"], dt), np.gradient(base["base_y"], dt)
    c, s = np.cos(yaw), np.sin(yaw)
    vel = np.stack([c * vx_w + s * vy_w, -s * vx_w + c * vy_w, np.gradient(base["base_z"], dt)], 1)
    return vel, np.gradient(yaw, dt), base["base_z"] - base["base_z"][0]


def keypoints(model, names, q):
    d = mujoco.MjData(model)
    adr = [model.joint(n).qposadr[0] for n in names]
    ids = [model.body(b).id for b in KEY_BODIES]
    pel = model.body("pelvis").id
    out = np.empty((len(q), len(ids), 3))
    for t in range(len(q)):
        d.qpos[:] = 0
        d.qpos[3] = 1.0
        d.qpos[adr] = q[t]
        mujoco.mj_kinematics(model, d)
        R, p = d.xmat[pel].reshape(3, 3), d.xpos[pel]
        out[t] = (d.xpos[ids] - p) @ R
    return out


def build_bank(items, model, names, dt=0.02, max_s=10.0, lo=None, hi=None):
    """items: [(clip_id, Clip, category, level)]. Returns (MotionBank, report)."""
    segs, report = [], {"kept": [], "dropped_hops": [], "errors": []}
    T = int(round(max_s / dt))
    for cid, clip, cat, level in items:
        try:
            t, q, base, s = resample(clip, names, dt)
        except ValueError as e:
            report["errors"].append((cid, str(e)))
            continue
        if cat == "small_hops" and not hop_ok(base["base_z"]):
            report["dropped_hops"].append(cid)
            continue
        if lo is not None:
            q = np.clip(q, lo, hi)
        vel, yaw_rate, height = root_signals(base, dt)
        kp = keypoints(model, names, q)
        for k in range(0, len(t), T):
            n = min(T, len(t) - k)
            if n < int(1.0 / dt):                       # drop tails shorter than 1 s
                continue
            segs.append((f"{cid}#{k // T}", q[k:k + n], vel[k:k + n], height[k:k + n] - height[k],
                         yaw_rate[k:k + n], kp[k:k + n], CATEGORIES.index(cat), level))
        report["kept"].append((cid, round(float(s), 2), round(len(t) * dt, 1)))
    if not segs:
        raise ValueError("no clip survived")

    def pad(a):
        return np.concatenate([a, np.repeat(a[-1:], T - len(a), 0)]) if len(a) < T else a
    bank = MotionBank(
        joints=np.stack([pad(x[1]) for x in segs]).astype(np.float32),
        root_vel=np.stack([pad(x[2]) for x in segs]).astype(np.float32),
        height=np.stack([pad(x[3]) for x in segs]).astype(np.float32),
        yaw_rate=np.stack([pad(x[4]) for x in segs]).astype(np.float32),
        keypoints=np.stack([pad(x[5]) for x in segs]).astype(np.float32),
        length=np.array([len(x[1]) for x in segs], np.int32),
        category=np.array([x[6] for x in segs], np.int32), level=np.array([x[7] for x in segs], np.int32),
        ids=np.array([x[0] for x in segs]), dt=dt)
    return bank, report


def retarget_file(path):
    """One CMU .bvh -> (Clip, None) or (None, error). Top-level (picklable) for the parallel bank build."""
    from pathlib import Path
    from ..mocap.bvh import parse
    from ..mocap.retarget_clip import MocapConfig, bvh_to_clip
    p = Path(path)
    if not p.exists():
        return None, "not fetched"
    try:
        return bvh_to_clip(parse(p.read_text()), MocapConfig(drop_first_frame=True)), None
    except Exception as e:  # noqa: BLE001
        return None, f"retarget: {e}"
