"""Playground 0.2.0 (MJX / JAX) training env: STOCK G1 joystick with a LEGS-ONLY policy + upper-body disturbances.

Design 2026-11-29: the policy outputs 12 leg actions. The 17 upper-body joints of the stock G1 (waist 3, arms 14; the
stock model has no neck) follow a disturbance process, exactly like the webcam copy will drive them live:
  mode 0 hold      : upper body at the default pose (plain walking),
  mode 1 random    : per-joint random goals inside the safety.yaml-tightened limits, approached at 20-100 % of the
                     safety.yaml speed caps, re-sampled every ~0.5-2 s,
  mode 2 clips     : upper-body channels of retargeted TRAINING mocap clips (CMU, held-out subjects excluded), slowed
                     under the caps beforehand (optional bank; without one, mode 2 falls back to mode 1).
The same `disturbance.step` (speed- and range-limited) runs here in jax.numpy and on the host in numpy.
Leg-only regularisers: pose / stand-still / action-rate costs use the 12 leg joints (the policy can't move the rest).
Imports jax / playground: training machines only (Colab / RunPod, or a CPU venv for the smoke test), never .venv.
"""
from __future__ import annotations

import jax
import jax.numpy as jp
import numpy as np
from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.g1 import joystick as g1j

from .. import disturbance as dist
from ..mjcf import expected_limits


def default_config():
    cfg = g1j.default_config()
    cfg.upper_body = dict(mode_probs=[0.2, 0.6, 0.2], hold_s=[0.5, 2.0], speed_fraction=[0.2, 1.0],
                          external=False)   # external=True (eval): info["ub_target"] is set by the caller each step
    return cfg


class G1LegsJoystick(g1j.Joystick):
    def __init__(self, task: str = "flat_terrain", config=None, config_overrides=None, clip_bank: np.ndarray | None = None):
        mjx_env.ensure_menagerie_exists()     # G1 meshes (MuJoCo Menagerie, pinned commit); registry.load does this too
        super().__init__(task=task, config=config or default_config(), config_overrides=config_overrides)
        names = [self._mj_model.joint(i).name for i in range(1, self._mj_model.njnt)]       # qpos[7:] order
        self._joint_names = names
        self._leg_idx = jp.array([names.index(n) for n in dist.LEGS])
        self.up_names = [n for n in dist.UPPER_BODY if n in names]
        self._up_idx = jp.array([names.index(n) for n in self.up_names])
        ours = expected_limits()
        lo_m, hi_m = self._mj_model.jnt_range[1:].T
        lo = np.array([max(lo_m[names.index(n)], ours[n][0]) for n in self.up_names])
        hi = np.array([min(hi_m[names.index(n)], ours[n][1]) for n in self.up_names])
        self._up_lo, self._up_hi = jp.array(lo), jp.array(hi)
        self._up_caps = jp.array([dist.speed_cap(n) for n in self.up_names])
        self._up_default = jp.clip(self._default_pose[self._up_idx], self._up_lo, self._up_hi)
        ub = self._config.upper_body
        self._mode_p = jp.array(ub["mode_probs"], dtype=jp.float32)
        self._hold_s, self._speed_frac = ub["hold_s"], ub["speed_fraction"]
        self._external = bool(ub.get("external", False))
        if clip_bank is not None:
            bank = np.clip(np.asarray(clip_bank, np.float32), lo, hi)       # (K, T, n_up), already slowed + resampled
            self._bank = jp.array(bank)
        else:
            self._bank = None

    @property
    def action_size(self) -> int:
        return 12

    # ------------------------------------------------------------------ disturbance
    def _new_goals(self, rng):
        k1, k2 = jax.random.split(rng)
        goal = jax.random.uniform(k1, self._up_lo.shape, minval=self._up_lo, maxval=self._up_hi)
        speed = self._up_caps * jax.random.uniform(k2, self._up_caps.shape, minval=self._speed_frac[0],
                                                   maxval=self._speed_frac[1])
        return goal, speed

    def _ub_init(self, info, rng, qpos_joints):
        k1, k2, k3 = jax.random.split(rng, 3)
        mode = jax.random.choice(k1, 3, p=self._mode_p)
        if self._bank is None:
            mode = jp.where(mode == 2, 1, mode)
        goal, speed = self._new_goals(k2)
        info["ub_mode"] = mode
        info["ub_goal"], info["ub_speed"] = goal, speed
        info["ub_target"] = jp.clip(qpos_joints[self._up_idx], self._up_lo, self._up_hi)
        info["ub_clip"] = jax.random.randint(k3, (), 0, 1 if self._bank is None else self._bank.shape[0])
        info["ub_t"] = jp.zeros((), jp.int32)
        return info

    def _ub_step(self, info, rng):
        k1, k2 = jax.random.split(rng)
        p_resample = self.dt / ((self._hold_s[0] + self._hold_s[1]) / 2)
        resample = jax.random.bernoulli(k1, p_resample, self._up_lo.shape)
        g_new, s_new = self._new_goals(k2)
        goal = jp.where(resample, g_new, info["ub_goal"])
        speed = jp.where(resample, s_new, info["ub_speed"])
        if self._bank is not None:
            t = jp.mod(info["ub_t"], self._bank.shape[1])
            clip_goal = self._bank[info["ub_clip"], t]
        else:
            clip_goal = goal
        mode = info["ub_mode"]
        g = jp.where(mode == 0, self._up_default, jp.where(mode == 1, goal, clip_goal))
        s = jp.where(mode == 1, speed, self._up_caps)
        info["ub_target"] = dist.step(jp, info["ub_target"], g, s, self.dt, self._up_lo, self._up_hi)
        info["ub_goal"], info["ub_speed"], info["ub_t"] = goal, speed, info["ub_t"] + 1
        return info

    # ------------------------------------------------------------------ env api
    def reset(self, rng):
        rng, k_ub = jax.random.split(rng)
        state = super().reset(rng)
        info = dict(state.info)
        info["last_act"] = jp.zeros(12)
        info["last_last_act"] = jp.zeros(12)
        info = self._ub_init(info, k_ub, state.data.qpos[7:])
        contact = jp.array([state.data.sensordata[self._mj_model.sensor_adr[s]] > 0
                            for s in self._feet_floor_found_sensor])
        return state.replace(info=info, obs=self._get_obs(state.data, info, contact))

    def full_action(self, leg_action, ub_target):
        """29-dim action of the stock env: legs from the policy, upper body = the disturbance targets."""
        a = jp.zeros(self.mjx_model.nu)
        a = a.at[self._leg_idx].set(leg_action)
        return a.at[self._up_idx].set((ub_target - self._default_pose[self._up_idx]) / self._config.action_scale)

    def step(self, state, action):
        info = dict(state.info)
        info["rng"], k_ub = jax.random.split(info["rng"])
        if not self._external:
            info = self._ub_step(info, k_ub)
        prev = info["last_act"]
        state = super().step(state.replace(info=info), self.full_action(action, info["ub_target"]))
        info = dict(state.info)
        info["last_last_act"], info["last_act"] = prev, action              # leg actions only
        return state.replace(info=info)

    # ------------------------------------------------------------------ leg-only regularisers
    def _cost_pose(self, qpos):
        return jp.sum(jp.square(qpos[self._leg_idx] - self._default_pose[self._leg_idx]))

    def _cost_stand_still(self, commands, qpos):
        cost = jp.sum(jp.abs(qpos[self._leg_idx] - self._default_pose[self._leg_idx]))
        return cost * (jp.linalg.norm(commands) < 0.01)

    def _cost_action_rate(self, act, last_act, last_last_act):
        del last_last_act
        if act.shape[-1] != last_act.shape[-1]:
            act = act[self._leg_idx]
        return jp.sum(jp.square(act - last_act))
