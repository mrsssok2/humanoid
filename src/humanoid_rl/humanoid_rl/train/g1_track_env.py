"""Stage-2 tracking env (Playground 0.2.0, MJX / JAX, STOCK G1): full-body imitation of slowed CMU clips, gravity on.

Built on the stage-1 legs env so the stage-1 policy warm-starts it exactly (stage2/warmstart.py):
  action (29) = [legs 12: stage-1 semantics (default + action_scale * a) | upper 17: residual around the reference
               (target = ref + RESIDUAL_SCALE * a, clipped to the safety.yaml-tightened limits)]
  obs = stage-1 obs (unchanged, first) + 109 at the END: 3 causal reference frames (t, t-1, t-2) of 29 joint targets rel.
        default, reference root velocity (body frame), root height (rel.), yaw rate, last upper residual (17).
        NO future frames (live, the webcam has none). The stage-1 command slot carries the reference root velocity.
  reference playback: every clip starts from the standing pose and blends in to its FIRST frame (held there) over
        max(RAMP_S, largest joint offset / (0.9 x the joint's speed cap)) (ramp_s_for: the ramp-in never exceeds the
        caps), then plays; it is played EXTRA-slow
        (curriculum x1.5 -> x1.0) on top of the cap-limited speed of the bank. Clip end -> done (success).
  rewards: stage-1 balance / regularisation terms (pose / stand-still / hip-knee deviation / feet-phase OFF: they fight
        squats, lunges, kicks) + joint tracking, key-body tracking (pelvis frame), root height tracking, a hinge
        penalty on target speed above the safety.yaml caps; early termination when a key body strays more than
        0.60 - 0.05 * (level - 1) m from the reference.
  curriculum: per env, in info (kept across Playground's autoreset), see stage2/curriculum.py.
Stage-1 base: default_config(variant) = that stage-1 variant's settings + the stage-2 changes (the trainer / evaluator
always pass it; G1TrackEnv(bank) without a config builds v1, for the toy env tests only).
eval_mode=True: no curriculum, no extra slow-down, the clip of each env is set by the caller (info["clip"]).
"""
from __future__ import annotations

import jax
import jax.numpy as jp
import mujoco
import numpy as np

from .. import disturbance as dist
from ..stage2 import curriculum as cur
from ..stage2 import speedcap as sc
from ..stage2 import roottrack as rt
from ..stage2.reference import CATEGORIES, KEY_BODIES, N_REF_FEATURES, MotionBank, causal_indices, ramp, ramp_s_for
from .g1_legs_env import G1LegsJoystick, default_config as legs_default_config

RESIDUAL_SCALE = 0.25
N_NEW_OBS = N_REF_FEATURES + 17


def default_config(variant: str):
    """The stage-1 `variant`'s legs config (the warm start's) with the stage-2 changes on top."""
    cfg = legs_default_config(variant)
    cfg.upper_body["external"] = True                        # the upper body follows the reference, not the disturbance
    s = cfg.reward_config.scales
    for k in ("pose", "stand_still", "joint_deviation_hip", "joint_deviation_knee", "feet_phase", "feet_air_time"):
        s[k] = 0.0
    cfg.stage2 = dict(track_joint=2.0, track_joint_sigma=0.3, track_keypoint=2.0, track_keypoint_sigma=0.10,
                      track_height=0.5, track_height_sigma=0.05, speed_cap=-1.0,
                      term_keypoint_m=0.60, term_keypoint_per_level=0.05,
                      root_pos=0.0, root_heading=0.0, stand_drift=0.0,   # root tracking: OFF (--root-track)
                      root_pos_lin=0.0, root_heading_lin=0.0,            # linear root penalty: OFF (--root-track-linear)
                      speed_cap_bounded=0.0,                             # bounded speed-cap penalty: OFF (--speed-cap-bounded)
                      gate=0.0,                                          # safety-gate clamp + rate limit in the env: OFF (--gate-in-env)
                      raw_speed_count=0.0)                               # round 3 raw-speed near-count penalty: OFF (--raw-speed-penalty)                                          # safety-gate clamp + rate limit in the env: OFF (--gate-in-env)
    return cfg


class G1TrackEnv(G1LegsJoystick):
    def __init__(self, bank: MotionBank, task: str = "flat_terrain", config=None, config_overrides=None,
                 eval_mode: bool = False, variant: str = "v1"):
        super().__init__(task=task, config=config or default_config(variant), config_overrides=config_overrides)
        if abs(bank.dt - self.dt) > 1e-9:
            raise ValueError(f"bank dt {bank.dt} != env dt {self.dt}: resample the bank")
        self.eval_mode = eval_mode
        self._s2 = dict(self._config.stage2)
        self._b_joints = jp.asarray(bank.joints)
        self._b_vel = jp.asarray(bank.root_vel)
        self._b_height = jp.asarray(bank.height)
        self._b_yaw = jp.asarray(bank.yaw_rate)
        self._b_kp = jp.asarray(bank.keypoints)
        self._b_len = jp.asarray(bank.length)
        self._b_cat = jp.asarray(bank.category)
        n_cat = len(CATEGORIES)
        cats = np.asarray(bank.category)
        lv = np.asarray(bank.level)
        per = [np.flatnonzero(cats == c) for c in range(n_cat)]
        width = max(1, max(len(p) for p in per))
        table = np.zeros((n_cat, width), np.int32)
        for c, p in enumerate(per):
            table[c, :len(p)] = p
        self._cat_table = jp.asarray(table)
        self._cat_count = jp.asarray([len(p) for p in per])
        self._cat_level = jp.asarray([int(lv[p[0]]) if len(p) else 99 for p in per])
        self._kp_ids = jp.asarray([self._mj_model.body(n).id for n in KEY_BODIES])
        self._pelvis_id = self._mj_model.body("pelvis").id
        # key bodies of the default pose (for the ramp-in), pelvis frame
        d = mujoco.MjData(self._mj_model)
        d.qpos[:] = self._mj_model.keyframe("knees_bent").qpos
        mujoco.mj_forward(self._mj_model, d)
        R, p = d.xmat[self._pelvis_id].reshape(3, 3), d.xpos[self._pelvis_id]
        self._kp_default = jp.asarray((d.xpos[np.asarray(self._kp_ids)] - p) @ R)
        self._all_caps = jp.asarray([dist.speed_cap(n) for n in self._joint_names])
        caps, dflt = np.asarray(self._all_caps), np.asarray(self._default_pose)
        self._b_ramp = jp.asarray([ramp_s_for(np.asarray(bank.joints)[k, 0], dflt, caps)
                                   for k in range(len(bank.length))], jp.float32)
        from ..mjcf import expected_limits
        ours = expected_limits()
        lo_m, hi_m = self._mj_model.jnt_range[1:].T
        names = self._joint_names
        self._leg_lo = jp.asarray([max(lo_m[names.index(n)], ours[n][0]) for n in dist.LEGS])
        self._leg_hi = jp.asarray([min(hi_m[names.index(n)], ours[n][1]) for n in dist.LEGS])
        self._gate_on = float(self._s2.get("gate", 0.0)) > 0.0      # INC-0071: train under the live RLGate's limits
        if self._gate_on:
            from ..stage2.gate import gate_arrays
            g_lo, g_hi, g_step = gate_arrays(list(names[:29]))     # actuator order (= STOCK_G1_JOINTS)
            self._g_lo, self._g_hi, self._g_step = (jp.asarray(x, jp.float32) for x in (g_lo, g_hi, g_step))

    @property
    def action_size(self) -> int:
        return 29

    # ------------------------------------------------------------------ reference
    def _ref(self, info, t_frame):
        """Ramped reference at integer frame t_frame of the env's clip: joints (29), vel (3), height, yaw rate, kp."""
        c = info["clip"]
        t = jp.minimum(t_frame, self._b_len[c] - 1)
        r = ramp(jp, info["ep_t"], self._b_ramp[c])
        q = self._default_pose + r * (self._b_joints[c, t] - self._default_pose)
        kp = self._kp_default + r * (self._b_kp[c, t] - self._kp_default)
        return q, r * self._b_vel[c, t], r * self._b_height[c, t], r * self._b_yaw[c, t], kp

    def _ref_features(self, info):
        c = info["clip"]
        t = jp.minimum(jp.floor(info["ref_t"]).astype(jp.int32), self._b_len[c] - 1)
        idx = causal_indices(jp, t)
        r = ramp(jp, info["ep_t"], self._b_ramp[c])
        frames = self._default_pose + r * (self._b_joints[c, idx] - self._default_pose)          # (3, 29)
        return jp.concatenate([(frames - self._default_pose).ravel(), r * self._b_vel[c, t],
                               jp.atleast_1d(r * self._b_height[c, t]), jp.atleast_1d(r * self._b_yaw[c, t]),
                               info["last_upper"]])

    def _get_obs(self, data, info, contact):
        obs = super()._get_obs(data, info, contact)
        feat = self._ref_features(info) if "clip" in info else jp.zeros(N_NEW_OBS)
        return {"state": jp.concatenate([obs["state"], feat]),
                "privileged_state": jp.concatenate([obs["privileged_state"], feat])}

    # ------------------------------------------------------------------ curriculum
    def _sample_clip(self, rng, level, fail_ema):
        k1, k2, k3, k4 = jax.random.split(rng, 4)
        lv = cur.sample_level(jp, level, jax.random.uniform(k1), jax.random.uniform(k2))
        ok = (self._cat_count > 0) & (self._cat_level == lv)
        ok = jp.where(ok.any(), ok, (self._cat_count > 0) & (self._cat_level <= lv))
        ok = jp.where(ok.any(), ok, self._cat_count > 0)
        w = cur.category_weights(jp, fail_ema) * ok
        cat = jax.random.categorical(k3, jp.log(w + 1e-12))
        k = jp.floor(jax.random.uniform(k4) * self._cat_count[cat]).astype(jp.int32)
        return self._cat_table[cat, k]

    def _s2_init(self, info, rng):
        info["level"] = jp.ones((), jp.int32)
        info["succ_ema"] = jp.zeros(())
        info["n_at_level"] = jp.zeros((), jp.int32)
        info["fail_ema"] = jp.zeros(len(CATEGORIES))
        info["clip"] = self._sample_clip(rng, info["level"], info["fail_ema"])
        info["ref_t"] = jp.zeros(())
        info["ep_t"] = jp.zeros(())
        info["slow"] = jp.where(self.eval_mode, 1.0, cur.extra_slow(jp, info["succ_ema"]))
        info["last_upper"] = jp.zeros(17)
        info["ref_upper_target"] = self._default_pose[self._up_idx]
        info["ub_target"] = jp.clip(self._default_pose[self._up_idx], self._up_lo, self._up_hi)
        info["command"] = jp.zeros(3)
        info["ref_xy"] = jp.zeros(2)              # anchored to the robot on the first step of every episode
        info["ref_yaw"] = jp.zeros(())
        info["raw_targets"] = jp.zeros(29)        # targets before the in-env gate (= motor_targets when it is off)
        info["gate_active"] = jp.zeros(())
        return info

    # ------------------------------------------------------------------ env api
    def reset(self, rng):
        rng, k = jax.random.split(rng)
        state = super().reset(rng)
        info = self._s2_init(dict(state.info), k)
        q0 = state.data.qpos                       # reference root path starts at the robot (re-anchored after autoreset)
        info["ref_xy"], info["ref_yaw"] = q0[0:2], 2.0 * jp.arctan2(q0[6], q0[3])
        metrics = dict(state.metrics)                 # same pytree structure in reset and step (jax requirement)
        for key in ("track_joint", "track_keypoint", "track_height", "speed_cap", "track_root_pos", "track_root_heading",
                    "stand_drift", "root_pos_err", "root_heading_err", "speed_cap_bounded", "raw_speed_count"):
            metrics[f"reward/{key}"] = jp.zeros(())
        metrics["level"] = jp.ones(())
        state = state.replace(metrics=metrics)
        contact = jp.array([state.data.sensordata[self._mj_model.sensor_adr[s]] > 0
                            for s in self._feet_floor_found_sensor])
        return state.replace(info=info, obs=self._get_obs(state.data, info, contact))

    def step(self, state, action):
        info = dict(state.info)
        t_now = jp.floor(info["ref_t"]).astype(jp.int32)
        q_ref, v_ref, h_ref, yaw_ref, kp_ref = self._ref(info, t_now)
        up_ref = jp.clip(q_ref[self._up_idx], self._up_lo, self._up_hi)
        info["ref_upper_target"] = up_ref
        info["ub_target"] = jp.clip(up_ref + RESIDUAL_SCALE * action[12:], self._up_lo, self._up_hi)
        info["command"] = jp.array([v_ref[0], v_ref[1], yaw_ref])
        # first step of an episode: compare with the actuators' actual command, not the stale / zero info value
        prev_targets = jp.where(info["ep_t"] <= 0.0, state.data.ctrl, info["motor_targets"])
        # reference root path (world): anchored to the robot's pose on an episode's first step, then integrated from
        # the reference root velocity / yaw rate at the PLAYED speed (extra-slow curriculum: divided by slow)
        q0 = state.data.qpos
        first = info["ep_t"] <= 0.0
        ref_xy = jp.where(first, q0[0:2], info["ref_xy"])
        ref_yaw = jp.where(first, 2.0 * jp.arctan2(q0[6], q0[3]), info["ref_yaw"])
        info["ref_xy"], info["ref_yaw"] = rt.integrate(jp, ref_xy, ref_yaw, v_ref[:2] / info["slow"],
                                                       yaw_ref / info["slow"], self.dt)
        standing = rt.is_standing(jp, v_ref[:2], yaw_ref)
        # advance the reference BEFORE the parent computes the observation: obs shows what the next action acts on
        ramping = info["ep_t"] < self._b_ramp[info["clip"]]       # hold the first frame while blending in
        info["ref_t"] = info["ref_t"] + jp.where(ramping, 0.0, 1.0 / info["slow"])
        info["ep_t"] = info["ep_t"] + self.dt
        info["last_upper"] = action[12:]
        # leg targets clipped to the safety.yaml-tightened limits (the safety node does the same live)
        leg_t = jp.clip(self._default_pose[self._leg_idx] + self._config.action_scale * action[:12],
                        self._leg_lo, self._leg_hi)
        leg_a = (leg_t - self._default_pose[self._leg_idx]) / self._config.action_scale
        raw = jp.zeros(29).at[self._leg_idx].set(leg_t).at[self._up_idx].set(info["ub_target"])
        info["raw_targets"] = raw
        if self._gate_on:       # the live gate, against the previous command (actuator ctrl on an episode's first step)
            from ..stage2.gate import gate_step
            gated, info["gate_active"] = gate_step(jp, prev_targets, raw, self._g_lo, self._g_hi, self._g_step)
            leg_a = (gated[self._leg_idx] - self._default_pose[self._leg_idx]) / self._config.action_scale
            info["ub_target"] = gated[self._up_idx]
        else:
            info["gate_active"] = jp.zeros(())
        state = super().step(state.replace(info=info), leg_a)
        info, data = dict(state.info), state.data

        # stage-2 rewards (robot after the step vs the reference the step aimed at)
        s = self._s2
        q = data.qpos[7:]
        e_j = jp.mean(jp.square(q - q_ref))
        R = data.xmat[self._pelvis_id].reshape(3, 3)
        kp = (data.xpos[self._kp_ids] - data.xpos[self._pelvis_id]) @ R
        d_kp = jp.linalg.norm(kp - kp_ref, axis=-1)
        h0 = self._init_q[2]
        # gate on: penalise what the policy ASKED for (the gated command never exceeds the caps)
        speed = jp.abs((info["raw_targets"] if self._gate_on else info["motor_targets"]) - prev_targets) / self.dt
        terms = {
            "track_joint": jp.exp(-e_j / s["track_joint_sigma"] ** 2),
            "track_keypoint": jp.exp(-jp.mean(jp.square(d_kp)) / s["track_keypoint_sigma"] ** 2),
            "track_height": jp.exp(-jp.square(data.qpos[2] - (h0 + h_ref)) / s["track_height_sigma"] ** 2),
            "speed_cap": jp.sum(jp.maximum(0.0, speed - self._all_caps)),
            "speed_cap_bounded": sc.bounded(jp, jp.sum(jp.maximum(0.0, speed - self._all_caps))),
            "raw_speed_count": sc.count_excess(jp, speed, self._all_caps),   # raw speed when the gate is on (plan 30)
            **rt.terms(jp, data.qpos[0:2], 2.0 * jp.arctan2(data.qpos[6], data.qpos[3]), info["ref_xy"], info["ref_yaw"],
                       data.qvel[0:2], standing),
        }
        s = dict(s, track_root_pos=s["root_pos"], track_root_heading=s["root_heading"],
                 root_pos_err=s["root_pos_lin"], root_heading_err=s["root_heading_lin"])
        reward = state.reward + self.dt * sum(s[k] * v for k, v in terms.items())
        for k, v in terms.items():
            state.metrics[f"reward/{k}"] = v

        # episode end: fall (parent), key body too far (curriculum threshold), clip finished (success)
        thr = s["term_keypoint_m"] - s["term_keypoint_per_level"] * (info["level"] - 1).astype(jp.float32)
        strayed = jp.max(d_kp) > thr
        finished = info["ref_t"] >= (self._b_len[info["clip"]] - 1).astype(jp.float32)
        fell = state.done > 0
        done = fell | strayed | finished
        success = finished & ~fell & ~strayed
        info = self._end_of_episode(info, done, success)
        state.metrics["level"] = info["level"].astype(jp.float32)
        return state.replace(info=info, reward=reward, done=done.astype(reward.dtype))

    def _end_of_episode(self, info, done, success):
        if self.eval_mode:
            info["ref_t"] = jp.where(done, 0.0, info["ref_t"])
            info["ep_t"] = jp.where(done, 0.0, info["ep_t"])
            return info
        ema = jp.where(done, cur.ema_update(jp, info["succ_ema"], success.astype(jp.float32)), info["succ_ema"])
        n = info["n_at_level"] + done.astype(jp.int32)
        cat = self._b_cat[info["clip"]]
        f_new = info["fail_ema"].at[cat].set(cur.ema_update(jp, info["fail_ema"][cat], (~success).astype(jp.float32)))
        fail = jp.where(done, f_new, info["fail_ema"])
        lvl, ema, n = cur.promote(jp, info["level"], ema, n)
        info["rng"], k = jax.random.split(info["rng"])
        nxt = self._sample_clip(k, lvl, fail)
        info["level"], info["succ_ema"], info["n_at_level"], info["fail_ema"] = lvl, ema, n, fail
        info["clip"] = jp.where(done, nxt, info["clip"])
        info["ref_t"] = jp.where(done, 0.0, info["ref_t"])
        info["ep_t"] = jp.where(done, 0.0, info["ep_t"])
        info["slow"] = jp.where(done, cur.extra_slow(jp, ema), info["slow"])
        info["last_upper"] = jp.where(done, jp.zeros(17), info["last_upper"])
        return info
