"""Live stage-2 policy (numpy): the exported actor MLP, its 29 joint targets (as G1TrackEnv.step builds them) and the
loop that adds stop / fall handling. The targets go to the safety node (RLGate), never to the actuators."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .live_obs import stand_frame

N_LEGS = 12


class Stage2Policy:
    def __init__(self, weights, biases, activation, obs_mean, obs_std, default_pose, lo, hi,
                 action_scale: float = 0.5, residual_scale: float = 0.25):
        self.W = [np.asarray(w, float) for w in weights]
        self.B = [np.asarray(b, float) for b in biases]
        self.act_fn = activation
        self.mean, self.std = np.asarray(obs_mean, float), np.asarray(obs_std, float)
        self.default, self.lo, self.hi = (np.asarray(x, float) for x in (default_pose, lo, hi))
        self.scale, self.res = action_scale, residual_scale

    @classmethod
    def from_json(cls, path, default_pose, lo, hi, **kw):
        d = json.load(open(path))
        if len(d["biases"][-1]) != 29:
            raise ValueError(f"{path}: {len(d['biases'][-1])} outputs; a stage-2 policy has 29")
        return cls(d["weights"], d["biases"], d.get("activation", "swish"), d["obs_mean"], d["obs_std"],
                   default_pose, lo, hi, **kw)

    def act(self, obs):
        h = (np.asarray(obs, float) - self.mean) / self.std
        for k, (w, b) in enumerate(zip(self.W, self.B)):
            h = h @ w + b
            if k < len(self.W) - 1:
                h = h / (1.0 + np.exp(-h)) if self.act_fn in ("swish", "silu") else np.where(h > 0, h, np.expm1(h))
        return np.tanh(h)

    def targets(self, a, ref_upper):
        a = np.asarray(a, float)
        legs = np.clip(self.default[:N_LEGS] + self.scale * a[:N_LEGS], self.lo[:N_LEGS], self.hi[:N_LEGS])
        up_ref = np.clip(np.asarray(ref_upper, float), self.lo[N_LEGS:], self.hi[N_LEGS:])
        upper = np.clip(up_ref + self.res * a[N_LEGS:], self.lo[N_LEGS:], self.hi[N_LEGS:])
        return np.concatenate([legs, upper]), (legs - self.default[:N_LEGS]) / self.scale


@dataclass
class LoopOut:
    q: np.ndarray
    mode: str            # "track" | "stand" | "off"
    status: str


class LivePolicyLoop:
    def __init__(self, policy, builder, max_tilt_rad: float = 1.0, min_pelvis_z: float = 0.45):
        self.policy, self.b = policy, builder
        self.max_tilt, self.min_z = max_tilt_rad, min_pelvis_z
        self.stopped = self.fallen = False
        self.leg_hist = [np.zeros(N_LEGS), np.zeros(N_LEGS)]     # [k-1, k-2]
        self.last_upper = np.zeros(29 - N_LEGS)
        self.last_obs = None

    def clear_stop(self):
        self.stopped = False

    def _fell(self, state, pelvis_z):
        g = np.asarray(state.gravity, float)
        tilt = float(np.arccos(np.clip(-g[2] / max(np.linalg.norm(g), 1e-9), -1.0, 1.0)))
        return tilt > self.max_tilt or pelvis_z < self.min_z

    def tick(self, state, pelvis_z, ref, stop) -> LoopOut:
        if self.fallen or self._fell(state, pelvis_z):
            self.fallen = True
            return LoopOut(np.asarray(state.q, float).copy(), "off", "fallen")
        self.stopped = self.stopped or bool(stop)
        if self.stopped or ref is None:
            frame, mode, status = stand_frame(self.b.default), "stand", "stopped" if self.stopped else "no_reference"
        else:
            frame, mode, status = ref, "track", "ok"
        self.b.push(frame)
        obs = self.b.build(state, self.leg_hist[1], self.last_upper)
        self.last_obs = obs
        a = self.policy.act(obs)
        q, leg = self.policy.targets(a, self.b.ref_q_now[N_LEGS:])
        self.leg_hist = [leg, self.leg_hist[0]]
        self.last_upper = np.asarray(a, float)[N_LEGS:]
        return LoopOut(q, mode, status)
