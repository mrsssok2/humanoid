"""Public mocap (BVH) -> G1+ reference clip with OUR retargeting code (no new IK):
BVH joints -> 33 MediaPipe-layout landmarks (robot frame) -> retarget/legs.py (legs, URDF direction matching),
retargeter.py (arms, waist, head) -> clamped to the safety.yaml-tightened limits + base channels (x, y, z, yaw, roll).

Units: BVH units cancel out: base translation is scaled by (G1 leg length / mocap leg length).
Supported skeletons (joint names): CMU cgspeed BVH and Ubisoft LAFAN1 (see NAMES). Nothing here reads data from disk;
data stays local (data/mocap/, git-ignored) - see docs/rl_phase2_plan.md for each source's licence.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from humanoid_common.clip import Clip
from humanoid_teleop.retarget import landmarks as L
from humanoid_teleop.retarget.legs import leg_angles
from humanoid_teleop.retarget.pelvis import operator_pelvis_frame
from humanoid_teleop.retarget.retargeter import Retargeter, RetargetConfig

from ..mjcf import STAND_Z, URDF, expected_limits
from .bvh import Skeleton, fk

G1_LEG_M = 0.68           # G1+ hip-to-ankle length (thigh + shank, approx.), used only to scale base translation

# landmark -> candidate joint names (first present wins): CMU cgspeed | LAFAN1
NAMES = {
    "l_hip": ["LeftUpLeg"], "r_hip": ["RightUpLeg"], "l_knee": ["LeftLeg"], "r_knee": ["RightLeg"],
    "l_ankle": ["LeftFoot"], "r_ankle": ["RightFoot"], "l_toe": ["LeftToeBase", "LeftToe"], "r_toe": ["RightToeBase", "RightToe"],
    "l_sh": ["LeftArm"], "r_sh": ["RightArm"], "l_el": ["LeftForeArm"], "r_el": ["RightForeArm"],
    "l_wr": ["LeftHand"], "r_wr": ["RightHand"], "head": ["Head"], "neck": ["Neck", "Neck1"],
}


@dataclass
class MocapConfig:
    fps: float = 30.0              # output rate (resampled by frame skipping from the BVH rate)
    drop_first_frame: bool = False # True for the CMU cgspeed BVH: frame 0 is an added T-pose (READMEFIRST.txt)
    time_scale: float = 1.0        # > 1 slows the clip down (natural human walking exceeds the safety.yaml caps)


def _find(names, key):
    for n in NAMES[key]:
        if n in names:
            return names.index(n)
    raise KeyError(f"skeleton has none of {NAMES[key]} ({key})")


def to_robot_landmarks(P_bvh: np.ndarray, names: list) -> tuple[np.ndarray, np.ndarray]:
    """(T, J, 3) BVH (Y up) -> (T, 33, 3) MediaPipe-layout landmarks in the robot frame (x fwd, y left, z up), origin
    at the hip centre of each frame, heading fixed from frame 0; plus the (T, 3) root (hip centre) path, robot frame."""
    ix = {k: _find(names, k) for k in NAMES}
    up = np.array([0.0, 1.0, 0.0])
    y0 = P_bvh[0, ix["l_hip"]] - P_bvh[0, ix["r_hip"]]
    y0 = y0 - np.dot(y0, up) * up
    y0 /= np.linalg.norm(y0)
    x0 = np.cross(y0, up)
    Rb = np.stack([x0, y0, up])                      # rows: robot x, y, z in BVH coordinates
    P = P_bvh @ Rb.T                                 # (T, J, 3) robot frame
    T = P.shape[0]
    hipc = 0.5 * (P[:, ix["l_hip"]] + P[:, ix["r_hip"]])
    lm = np.full((T, 33, 3), np.nan)

    def put(k, v):
        lm[:, k] = v - hipc

    put(L.L_HIP, P[:, ix["l_hip"]]); put(L.R_HIP, P[:, ix["r_hip"]])
    put(25, P[:, ix["l_knee"]]); put(26, P[:, ix["r_knee"]])
    put(27, P[:, ix["l_ankle"]]); put(28, P[:, ix["r_ankle"]])
    put(29, P[:, ix["l_ankle"]]); put(30, P[:, ix["r_ankle"]])          # heel ~ ankle joint (foot direction = to toe)
    put(31, P[:, ix["l_toe"]]); put(32, P[:, ix["r_toe"]])
    for side, sh, el, wr in (("l", L.L_SHOULDER, L.L_ELBOW, L.L_WRIST), ("r", L.R_SHOULDER, L.R_ELBOW, L.R_WRIST)):
        put(sh, P[:, ix[f"{side}_sh"]]); put(el, P[:, ix[f"{side}_el"]]); put(wr, P[:, ix[f"{side}_wr"]])
        fore = P[:, ix[f"{side}_wr"]] - P[:, ix[f"{side}_el"]]
        hand = P[:, ix[f"{side}_wr"]] + 0.35 * fore                     # no finger joints used: extend the forearm
        idx, pky = (L.L_INDEX, L.L_PINKY) if side == "l" else (L.R_INDEX, L.R_PINKY)
        put(idx, hand); put(pky, hand)
    head, neck = P[:, ix["head"]], P[:, ix["neck"]]
    fwd = np.cross(P[:, ix["l_sh"]] - P[:, ix["r_sh"]], [0.0, 0.0, 1.0])          # left x up = forward
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True) + 1e-9
    leftv = P[:, ix["l_sh"]] - P[:, ix["r_sh"]]
    leftv /= np.linalg.norm(leftv, axis=1, keepdims=True) + 1e-9
    hs = np.linalg.norm(head - neck, axis=1, keepdims=True) + 1e-9
    put(L.NOSE, head + fwd * hs * 0.8)
    put(L.L_EAR, head + leftv * hs * 0.5); put(L.R_EAR, head - leftv * hs * 0.5)
    put(L.L_EYE, head + fwd * hs * 0.6 + leftv * hs * 0.2); put(L.R_EYE, head + fwd * hs * 0.6 - leftv * hs * 0.2)
    for k in (1, 3, 4, 6, 9, 10):                                         # inner/outer eye, mouth: near the nose
        lm[:, k] = lm[:, L.NOSE]
    return lm, hipc


def bvh_to_clip(skel: Skeleton, cfg: MocapConfig | None = None) -> Clip:
    cfg = cfg or MocapConfig()
    step = max(1, int(round(1.0 / (cfg.fps * skel.frame_time))))
    P = fk(skel)[(1 if cfg.drop_first_frame else 0)::step]
    lm, hipc = to_robot_landmarks(P, skel.names)
    leg = np.linalg.norm(lm[0, 23] - lm[0, 25]) + np.linalg.norm(lm[0, 25] - lm[0, 27])
    scale = G1_LEG_M / max(leg, 1e-9)
    rt = Retargeter(RetargetConfig(str(URDF), mirror=False, smoothing=False))
    lim = expected_limits()
    names = sorted(lim)
    base = ["base_x", "base_y", "base_z", "base_roll", "base_yaw"]
    rows, R0 = [], None
    dt = step * skel.frame_time * cfg.time_scale
    for t in range(lm.shape[0]):
        Rp = operator_pelvis_frame(lm[t])
        if R0 is None:
            R0 = Rp
        q = dict.fromkeys(names, 0.0)
        res = rt.retarget(lm[t] @ L.MP_TO_ROBOT, visibility=np.ones(33), t=t * dt)    # robot frame -> MediaPipe axes
        q.update({k: v for k, v in res.joints.items() if k in q})
        for side in ("left", "right"):
            la = leg_angles(lm[t], Rp, side)
            if la:
                q.update({k: v for k, v in la.items() if k in q})
        rel = R0.T @ Rp
        yaw = float(np.arctan2(rel[1, 0], rel[0, 0]))
        roll = float(np.arctan2(rel[2, 1], rel[2, 2]))
        d = (hipc[t] - hipc[0]) * scale
        vals = [min(max(q[n], lim[n][0]), lim[n][1]) for n in names]
        rows.append(vals + [d[0], d[1], STAND_Z + d[2], roll, yaw])
    return Clip(names + base, np.arange(len(rows)) * dt, np.array(rows), {"source": "mocap", "scale": scale})


def standing_test_skeleton(frames: int = 10) -> Skeleton:
    """A synthetic CMU-named standing skeleton (cm, Y up, facing +Z): for tests; no real data."""
    j = [("Hips", -1, [0, 95, 0]), ("LeftUpLeg", 0, [9, -5, 0]), ("LeftLeg", 1, [0, -42, 0]), ("LeftFoot", 2, [0, -42, 0]),
         ("LeftToeBase", 3, [0, -6, 14]), ("RightUpLeg", 0, [-9, -5, 0]), ("RightLeg", 5, [0, -42, 0]),
         ("RightFoot", 6, [0, -42, 0]), ("RightToeBase", 7, [0, -6, 14]), ("Spine", 0, [0, 25, 0]),
         ("Neck", 9, [0, 25, 0]), ("Head", 10, [0, 10, 0]), ("LeftArm", 9, [18, 22, 0]), ("LeftForeArm", 12, [0, -28, 0]),
         ("LeftHand", 13, [0, -25, 0]), ("RightArm", 9, [-18, 22, 0]), ("RightForeArm", 15, [0, -28, 0]),
         ("RightHand", 16, [0, -25, 0])]
    names = [a for a, _, _ in j]
    chans = [["Xposition", "Yposition", "Zposition", "Zrotation", "Xrotation", "Yrotation"]] + [[] for _ in j[1:]]
    frames_ = np.zeros((frames, 6))
    return Skeleton(names, [p for _, p, _ in j], np.array([o for _, _, o in j], float), chans, frames_, 1 / 30)


def min_time_scale(clip: Clip, margin: float = 0.9) -> float:
    """Smallest slow-down (>= 1) that keeps every joint of `clip` under margin x its safety.yaml speed cap
    (arm/waist/neck caps, legs caps): clips are slowed, never trained above the caps (user decision 2026-11-29)."""
    import yaml
    from ..mjcf import SAFETY_YAML
    d = yaml.safe_load(SAFETY_YAML.read_text())

    def cap(n):
        groups = d["legs"]["velocity_caps_rad_s"] if any(k in n for k in ("hip", "knee", "ankle")) else d["velocity_caps_rad_s"]
        return next((float(v) for g, v in groups.items() if g in n), float(d["default_velocity_cap_rad_s"]))
    idx = [k for k, n in enumerate(clip.joint_names) if not n.startswith("base_")]
    if len(clip.times) < 2:
        return 1.0
    v = np.abs(np.diff(clip.positions[:, idx], axis=0)) / np.diff(clip.times)[:, None]
    ratio = v.max(axis=0) / np.array([margin * cap(clip.joint_names[k]) for k in idx])
    return float(max(1.0, ratio.max()))
