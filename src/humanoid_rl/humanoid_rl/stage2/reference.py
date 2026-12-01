"""Stage-2 reference motions: the bank format, causal playback helpers, and the motion-set split guard.

A MotionBank holds retargeted, cap-slowed, resampled clips for the STOCK G1 (29 joints, Playground order):
  joints   (K, T, 29) joint targets (rad)          root_vel (K, T, 3) root velocity in the root (body) frame
  height   (K, T)     root height rel. frame 0     yaw_rate (K, T)    root yaw rate
  keypoints (K, T, 8, 3) pelvis-relative key bodies (KEY_BODIES), from MuJoCo FK of the reference pose
  length (K,), level (K,), category (K,) index into CATEGORIES, ids (K,), dt (s per frame)
  split    "train" / "dev" / "heldout" (the evaluator refuses a mismatch); "unknown" for banks built before the field
Clips are padded to T with their last frame. Built by scripts/build_motion_bank.py (local / Drive only, never git).
Live, the webcam reference has no future: the policy sees frames t, t-1, t-2 only (causal_indices).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

RAMP_S = 0.5                     # start every clip from the standing pose and blend in over 0.5 s
N_JOINTS = 29
N_REF_FEATURES = 3 * N_JOINTS + 5
CATEGORIES = ("walk", "turn", "side_step", "wave", "arm_gestures", "squat", "lunge", "kick", "dance", "small_hops")
KEY_BODIES = ("left_elbow_link", "right_elbow_link", "left_wrist_yaw_link", "right_wrist_yaw_link",
              "left_knee_link", "right_knee_link", "left_ankle_roll_link", "right_ankle_roll_link")


@dataclass
class MotionBank:
    joints: np.ndarray
    root_vel: np.ndarray
    height: np.ndarray
    yaw_rate: np.ndarray
    keypoints: np.ndarray
    length: np.ndarray
    level: np.ndarray
    category: np.ndarray
    ids: np.ndarray
    dt: float
    split: str = "unknown"

    def __post_init__(self):
        K, T, J = self.joints.shape
        assert J == N_JOINTS, f"bank joints must have {N_JOINTS} columns"
        assert self.root_vel.shape == (K, T, 3) and self.height.shape == (K, T) and self.yaw_rate.shape == (K, T)
        assert self.keypoints.shape[:2] == (K, T) and self.length.shape == (K,)
        assert np.all(self.length >= 1) and np.all(self.length <= T)

    def save(self, path):
        np.savez_compressed(path, **{k: (np.array(getattr(self, k)) if k == "split" else getattr(self, k))
                                     for k in self.__dataclass_fields__})

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        kw = {k: (float(d[k]) if k == "dt" else d[k]) for k in cls.__dataclass_fields__ if k != "split"}
        return cls(**kw, split=str(d["split"]) if "split" in d.files else "unknown")


def causal_indices(xp, t):
    """Frames the policy may see at integer frame t: t, t-1, t-2 (clamped at 0). Never a frame > t."""
    return xp.stack([t, xp.maximum(t - 1, 0), xp.maximum(t - 2, 0)])


def ramp(xp, t_s, ramp_s: float = RAMP_S):
    return xp.clip(t_s / ramp_s, 0.0, 1.0)


def ramp_s_for(q0, default, cap_rad_s, margin: float = 0.9) -> float:
    """Ramp-in length (s) so that blending from the standing pose to the clip's first frame (held there meanwhile)
    stays within margin x each joint's speed cap; never shorter than RAMP_S."""
    off = np.abs(np.asarray(q0, float) - np.asarray(default, float))
    return float(max(RAMP_S, np.max(off / (margin * np.asarray(cap_rad_s, float)))))


def hop_ok(base_z, max_rise: float = 0.10) -> bool:
    z = np.asarray(base_z, float)
    return bool(z.max() - z[0] <= max_rise + 1e-12)


DEV_SET = Path(__file__).resolve().parents[2] / "eval/dev_stage2.yaml"


def load_dev_set(path=DEV_SET) -> dict:
    import yaml
    return yaml.safe_load(open(path))


def split_ids(motion_set: dict, which: str, dev_set: dict | None = None) -> list:
    """Clip IDs of 'train', 'dev' or 'heldout' over all categories (unique, sorted). Raises if any ID is in both train
    and held-out. With dev_set, 'train' excludes every DEV clip; 'dev' needs dev_set."""
    if which not in ("train", "dev", "heldout"):
        raise ValueError(which)
    if which == "dev" and dev_set is None:
        raise ValueError("split 'dev' needs the DEV set (load_dev_set())")
    tr, ho = set(), set()
    for v in motion_set["categories"].values():
        tr |= set(v["train"])
        ho |= set(v["heldout"])
    if tr & ho:
        raise ValueError(f"motion set lists {sorted(tr & ho)[:5]} ... as both train and held-out")
    dev = {i for v in dev_set["categories"].values() for i in v["dev"]} if dev_set is not None else set()
    if dev & ho:
        raise ValueError(f"DEV set lists held-out clips {sorted(dev & ho)[:5]}")
    if which == "dev":
        return sorted(dev)
    return sorted(tr - dev if which == "train" else ho)


def categories_of(motion_set: dict, clip_id: str, which: str) -> list:
    return [c for c, v in motion_set["categories"].items() if clip_id in v[which]]


def categories_of_dev(dev_set: dict, clip_id: str) -> list:
    """The categories whose DEV rule selected the clip (it is scored only there)."""
    return [c for c, v in dev_set["categories"].items() if clip_id in v["dev"]]


def check_bank(bank: "MotionBank", which: str, motion_set: dict, dev_set: dict) -> None:
    """Refuse a (reused) bank unless it is tagged `which`, non-empty, and every segment's clip is in that split of THIS
    motion set + DEV set (a DEV or held-out clip can never reach training through a reused bank)."""
    if bank.split != which:
        raise ValueError(f"bank split {bank.split!r} != {which!r}")
    if len(bank.ids) == 0:
        raise ValueError("empty bank")
    allowed = set(split_ids(motion_set, which, dev_set=dev_set))
    bad = sorted({str(s).split("#")[0] for s in bank.ids} - allowed)
    if bad:
        raise ValueError(f"{len(bad)} clip(s) not in the {which} split of this motion set / DEV set: {bad[:10]}")
