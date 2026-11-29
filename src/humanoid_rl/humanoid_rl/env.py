"""CPU MuJoCo env SKELETON for RL phase 2 (flag rl_balance_policy): LEGS-ONLY velocity tracking with gravity ON.

This is the host-testable reference of the training env (same obs / action / reward / termination). Training runs
the MJX port in MuJoCo Playground (notebooks/rl_phase2_colab.ipynb); evaluation of trained policies runs HERE, on CPU,
against docs/rl_phase2_thresholds.yaml (scripts/rl_eval.py). No policy has been trained yet.

Design (2026-11-29): the policy controls the 12 LEG joints; waist / arms / neck (19) follow the webcam retarget
kinematically - here the upper-body disturbance generator (disturbance.py) drives them, so the legs learn to balance
under any copied upper-body motion.
obs (85, float32): base angular velocity (body frame, 3) | projected gravity (body frame, 3) | command vx vy wz (3) |
    leg pos - stand (12) | leg vel (12) | upper-body pos - stand (19) | upper-body vel (19) | last action (12) |
    gait phase sin, cos (2)
action (12) in [-1, 1]: leg target = stand pose + action_scale * action, clipped to the safety.yaml-tightened limits.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from .disturbance import LEGS, TRAIN_SEED_MAX, UPPER_BODY, Generator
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
        self.leg_i = np.array([self.names.index(n) for n in LEGS])
        self.up_i = np.array([self.names.index(n) for n in UPPER_BODY])
        self.upper_gen = Generator(UPPER_BODY, seed=0, kind="random_goals")       # training-split default
        self.upper_target = self.q0[self.up_i].copy()
        self.foot_geoms = {i for i in range(self.model.ngeom) if self.model.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE}
        self.floor = self.model.geom("floor").id
        self.obs_dim = 3 + 3 + 3 + 12 + 12 + 19 + 19 + 12 + 2
        self.rng = np.random.default_rng(0)
        self.last_action = np.zeros(12)
        self.last_targets: dict = {}
        self.cmd = np.zeros(3)
        self.t = 0.0
        self.upper_gen_auto = True

    # ------------------------------------------------------------------ api
    def reset(self, seed: int | None = None, cmd=None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("stand").id)
        self.cmd = np.array(cmd, float) if cmd is not None else np.array([self.rng.uniform(*r) for r in self.cfg.cmd_range])
        self.last_action[:] = 0.0
        self.t = 0.0
        if seed is not None and self.upper_gen_auto:
            self.upper_gen = Generator(UPPER_BODY, seed=seed % TRAIN_SEED_MAX, kind="random_goals")
        self.upper_gen.reset()
        self.upper_target = self.q0[self.up_i].copy()
        mujoco.mj_forward(self.model, self.data)
        return self._obs()

    def set_upper_body_profile(self, gen: Generator):
        """Eval: drive the upper body with this generator (held-out profile) instead of the training default."""
        self.upper_gen, self.upper_gen_auto = gen, False
        gen.reset()

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        if a.shape != (12,):
            raise ValueError(f"legs-only policy: action must have 12 entries, got {a.shape}")
        target = self.q0.copy()
        target[self.leg_i] += self.cfg.action_scale * a
        self.upper_target = self.upper_gen.next(self.cfg.ctrl_dt)
        target[self.up_i] = self.upper_target
        target = np.clip(target, self.lo, self.hi)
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
        return self._obs(), reward, done, {"reward_terms": terms, "fallen": fallen, "t": self.t,
                                           "upper_target": self.upper_target.copy()}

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
        q, qd = d.qpos[self.qadr] - self.q0, d.qvel[self.vadr]
        o = np.concatenate([ang, grav, self.cmd, q[self.leg_i], qd[self.leg_i], q[self.up_i], qd[self.up_i],
                            self.last_action, [np.sin(ph), np.cos(ph)]])
        return o.astype(np.float32)

    def _reward_terms(self, a):
        d, s = self.data, self.cfg.tracking_sigma
        _, lin, ang, grav = self.base_state()
        q = d.qpos[self.qadr][self.leg_i]
        lo, hi = self.lo[self.leg_i], self.hi[self.leg_i]
        margin = 0.05
        over = np.maximum(0, (lo + margin) - q) + np.maximum(0, q - (hi - margin))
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
