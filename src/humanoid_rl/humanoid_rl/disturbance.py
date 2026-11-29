"""Upper-body disturbance generator (legs-only design, 2026-11-29).

The RL policy controls the 12 LEG joints. Waist, arms (and the G1+ neck) follow the webcam retarget kinematically; in
training and evaluation they are driven by this generator so the legs learn to balance under them. Every target stays
inside the safety.yaml-tightened joint limits and moves no faster than the safety.yaml speed caps (user decision:
keep the caps, slow the motion).

`step()` is array-library agnostic (numpy for the host / eval, jax.numpy inside the Playground training env).
Generator is the host-side (numpy) version used by the evaluator; seeds >= TRAIN_SEED_MAX and the held-out CMU
subjects are reserved for evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import yaml

from .mjcf import SAFETY_YAML, expected_limits, stand_pose

LEGS = [f"{s}_{j}_joint" for s in ("left", "right")
        for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
UPPER_BODY = (["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
              + [f"{s}_{j}_joint" for s in ("left", "right")
                 for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch",
                           "wrist_yaw")]
              + ["neck_yaw_joint", "neck_pitch_joint"])
TRAIN_SEED_MAX = 1000                 # train: seed < 1000; eval: seed >= 1000
HELDOUT_CMU_SUBJECTS = ("35", "16")   # never used for training disturbances (eval_commands.yaml)


def speed_cap(name: str, safety: dict | None = None) -> float:
    d = safety or yaml.safe_load(SAFETY_YAML.read_text())
    groups = d["legs"]["velocity_caps_rad_s"] if any(k in name for k in ("hip", "knee", "ankle")) \
        else d["velocity_caps_rad_s"]
    return next((float(v) for g, v in groups.items() if g in name), float(d["default_velocity_cap_rad_s"]))


@dataclass
class Limits:
    names: list
    lo: np.ndarray = None
    hi: np.ndarray = None
    caps: np.ndarray = None
    default: np.ndarray = None

    def __post_init__(self):
        lim = expected_limits()
        d = yaml.safe_load(SAFETY_YAML.read_text())
        sp = stand_pose()
        self.lo = np.array([lim[n][0] for n in self.names])
        self.hi = np.array([lim[n][1] for n in self.names])
        self.caps = np.array([speed_cap(n, d) for n in self.names])
        self.default = np.array([sp[n] for n in self.names])


def step(xp, target, goal, speed, dt, lo, hi):
    """Move each joint toward its goal by at most speed*dt; stay in [lo, hi]. `speed` must already be <= the caps."""
    goal = xp.clip(goal, lo, hi)
    d = xp.clip(goal - target, -speed * dt, speed * dt)
    return xp.clip(target + d, lo, hi)


class Generator:
    """Host-side profile generator (eval_commands.yaml `upper_body` kinds)."""

    def __init__(self, names, seed: int = TRAIN_SEED_MAX, kind: str = "hold_default", split: str | None = None,
                 keys=None, clips=None, max_speed_fraction: float = 1.0, hold_s=(0.5, 2.0), seeds=None, **_):
        if split == "eval" and seed < TRAIN_SEED_MAX:
            raise ValueError(f"eval seeds must be >= {TRAIN_SEED_MAX}")
        if split == "train" and seed >= TRAIN_SEED_MAX:
            raise ValueError(f"train seeds must be < {TRAIN_SEED_MAX}")
        if kind not in ("hold_default", "random_goals", "scripted", "clips"):
            raise ValueError(f"unknown profile kind {kind!r}")
        self.names, self.kind, self.keys, self.clips = list(names), kind, keys or [], clips or []
        self.L = Limits(self.names)
        self.rng = np.random.default_rng(seed)
        self.frac = float(max_speed_fraction)
        self.hold_s = hold_s
        self._seq, self._k = None, 0

    # -- for the env: one target per control step
    def next(self, dt: float) -> np.ndarray:
        if self._seq is None or self._k >= len(self._seq):
            self._seq, self._k = self.sequence(int(round(60.0 / dt)), dt), 0
        out = self._seq[self._k]
        self._k += 1
        return out

    def reset(self):
        self._seq, self._k = None, 0

    def _resolve(self, key: dict) -> np.ndarray:
        g = self.L.default.copy()
        for n, v in key.items():
            k = self.names.index(n)
            g[k] = self.L.lo[k] if v == "lo" else self.L.hi[k] if v == "hi" else float(v)
        return np.clip(g, self.L.lo, self.L.hi)

    def sequence(self, T: int, dt: float) -> np.ndarray:
        L, caps = self.L, self.L.caps * min(self.frac, 1.0)
        tgt = L.default.copy()
        out = np.empty((T, len(self.names)))
        if self.kind == "clips":
            ref = self._clip_reference(T, dt)
        goal, speed = tgt.copy(), caps.copy()
        next_resample = 0.0
        for i in range(T):
            t = i * dt
            if self.kind == "random_goals" and t >= next_resample:
                goal = self.rng.uniform(L.lo, L.hi)
                speed = caps * self.rng.uniform(0.2, 1.0, len(caps))
                next_resample = t + self.rng.uniform(*self.hold_s) + float(np.max(np.abs(goal - tgt) / speed))
            elif self.kind == "scripted":
                key = {}
                for kt, kv in self.keys:
                    if t >= kt:
                        key = kv
                goal = self._resolve(key)
            elif self.kind == "clips":
                goal = ref[i]
            tgt = step(np, tgt, goal, speed, dt, L.lo, L.hi)
            out[i] = tgt
        return out

    def _clip_reference(self, T: int, dt: float) -> np.ndarray:
        from .mocap.retarget_clip import min_time_scale
        if not self.clips:
            raise ValueError("kind 'clips' needs clips=[Clip, ...] (retargeted upper-body channels)")
        frames = []
        while sum(len(f) for f in frames) < T:
            c = self.clips[int(self.rng.integers(len(self.clips)))]
            cols = [c.joint_names.index(n) if n in c.joint_names else None for n in self.names]
            s = min_time_scale(c)
            t_new = np.arange(0.0, c.times[-1] * s, dt)
            f = np.empty((len(t_new), len(self.names)))
            for j, col in enumerate(cols):
                f[:, j] = self.L.default[j] if col is None else np.interp(t_new, c.times * s, c.positions[:, col])
            frames.append(np.clip(f, self.L.lo, self.L.hi))
        return np.concatenate(frames)[:T]
