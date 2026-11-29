"""CPU MuJoCo env SKELETON for RL phase 2 (flag rl_balance_policy): velocity tracking with gravity ON.

This is the host-testable reference of the training env (same obs / action / reward / termination). Training runs
the MJX port in MuJoCo Playground (notebooks/rl_phase2_colab.ipynb); evaluation of trained policies runs HERE, on CPU,
against docs/rl_phase2_thresholds.yaml (scripts/rl_eval.py). No policy has been trained yet.

obs (104, float32): base angular velocity (body frame, 3) | projected gravity (body frame, 3) | command vx vy wz (3) |
    joint pos - stand pose (31) | joint vel (31) | last action (31) | gait phase sin, cos (2)
action (31) in [-1, 1]: joint target = stand pose + action_scale * action, clipped to the safety.yaml-tightened limits.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from .mjcf import OUT, expected_limits, joint_names, stand_pose


@dataclass
class EnvConfig:
    model_path: str = str(OUT)
    ctrl_dt: float = 0.02                 # 50 Hz policy
    episode_s: float = 20.0
    action_scale: float = 0.25
    cmd_range: tuple = ((-0.5, 0.5), (-0.3, 0.3), (-0.8, 0.8))     # the walking envelope we train (and claim)
    gait_hz: float = 1.25
    fall_z: float = 0.45
    fall_tilt: float = 0.9
    tracking_sigma: float = 0.25
    reward_scales: dict = field(default_factory=lambda: {
        "lin_vel_tracking": 1.0, "ang_vel_tracking": 0.5, "alive": 0.25, "lin_vel_z": -2.0, "ang_vel_xy": -0.05,
        "orientation": -1.0, "torques": -1e-5, "action_rate": -0.01, "joint_limit": -1.0})


class G1Env:
    def __init__(self, cfg: EnvConfig | None = None):
        self.cfg = cfg or EnvConfig()
        self.model = mujoco.MjModel.from_xml_path(self.cfg.model_path)
        self.data = mujoco.MjData(self.model)
        self.n_sub = int(round(self.cfg.ctrl_dt / self.model.opt.timestep))
        self.names = joint_names()
        assert self.model.nu == len(self.names) == 31
        lim = expected_limits()
        self.lo = np.array([lim[n][0] for n in self.names])
        self.hi = np.array([lim[n][1] for n in self.names])
        sp = stand_pose()
        self.q0 = np.array([sp[n] for n in self.names])
        self.qadr = np.array([self.model.joint(n).qposadr[0] for n in self.names])
        self.vadr = np.array([self.model.joint(n).dofadr[0] for n in self.names])
        self.act = np.array([self.model.actuator(n).id for n in self.names])
        self.foot_geoms = {i for i in range(self.model.ngeom) if self.model.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE}
        self.floor = self.model.geom("floor").id
        self.obs_dim = 3 + 3 + 3 + 31 + 31 + 31 + 2
        self.rng = np.random.default_rng(0)
        self.last_action = np.zeros(31)
        self.last_targets: dict = {}
        self.cmd = np.zeros(3)
        self.t = 0.0

    # ------------------------------------------------------------------ api
    def reset(self, seed: int | None = None, cmd=None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("stand").id)
        self.cmd = np.array(cmd, float) if cmd is not None else np.array([self.rng.uniform(*r) for r in self.cfg.cmd_range])
        self.last_action[:] = 0.0
        self.t = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self._obs()

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        target = np.clip(self.q0 + self.cfg.action_scale * a, self.lo, self.hi)
        self.last_targets = dict(zip(self.names, target.tolist()))
        self.data.ctrl[self.act] = target
        for _ in range(self.n_sub):
            mujoco.mj_step(self.model, self.data)
        self.t += self.cfg.ctrl_dt
        terms = self._reward_terms(a)
        reward = float(sum(self.cfg.reward_scales[k] * v for k, v in terms.items()) * self.cfg.ctrl_dt)
        fallen = self.fallen()
        done = fallen or self.t >= self.cfg.episode_s
        self.last_action = a
        return self._obs(), reward, done, {"reward_terms": terms, "fallen": fallen, "t": self.t}

    # ------------------------------------------------------------------ pieces
    def base_state(self):
        d = self.data
        R = d.xmat[self.model.body("pelvis").id].reshape(3, 3)
        lin_body = R.T @ d.qvel[0:3]          # free joint linear velocity is in the world frame
        ang_body = d.qvel[3:6].copy()         # free joint angular velocity is in the body frame
        grav_body = R.T @ np.array([0.0, 0.0, -1.0])
        return R, lin_body, ang_body, grav_body

    def _obs(self):
        d = self.data
        _, _, ang, grav = self.base_state()
        ph = 2 * np.pi * self.cfg.gait_hz * self.t
        o = np.concatenate([ang, grav, self.cmd, d.qpos[self.qadr] - self.q0, d.qvel[self.vadr], self.last_action,
                            [np.sin(ph), np.cos(ph)]])
        return o.astype(np.float32)

    def _reward_terms(self, a):
        d, s = self.data, self.cfg.tracking_sigma
        _, lin, ang, grav = self.base_state()
        q = d.qpos[self.qadr]
        margin = 0.05
        over = np.maximum(0, (self.lo + margin) - q) + np.maximum(0, q - (self.hi - margin))
        return {
            "lin_vel_tracking": float(np.exp(-np.sum((lin[:2] - self.cmd[:2]) ** 2) / s)),
            "ang_vel_tracking": float(np.exp(-(ang[2] - self.cmd[2]) ** 2 / s)),
            "alive": 1.0,
            "lin_vel_z": float(lin[2] ** 2),
            "ang_vel_xy": float(np.sum(ang[:2] ** 2)),
            "orientation": float(np.sum(grav[:2] ** 2)),
            "torques": float(np.sum(d.actuator_force ** 2)),
            "action_rate": float(np.sum((a - self.last_action) ** 2)),
            "joint_limit": float(np.sum(over)),
        }

    def fallen(self) -> bool:
        d = self.data
        _, _, _, grav = self.base_state()
        tilt = float(np.arccos(np.clip(-grav[2], -1.0, 1.0)))
        if d.qpos[2] < self.cfg.fall_z or tilt > self.cfg.fall_tilt:
            return True
        for c in d.contact[:d.ncon]:
            other = c.geom2 if c.geom1 == self.floor else c.geom1 if c.geom2 == self.floor else None
            if other is not None and other not in self.foot_geoms:
                return True
        return False
