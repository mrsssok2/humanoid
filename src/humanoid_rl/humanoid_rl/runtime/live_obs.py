"""Live stage-2 observation (numpy): measured robot state + the causal operator reference -> the 195-dim vector the
policy was trained on (obs_layout.STAGE2), reproducing G1TrackEnv / Playground's order of operations:
  * the obs is built BEFORE Playground advances the gait phase, so it shows the phase at the start of the step;
  * `command` is the reference at the frame BEFORE this tick's push, ramped with r(ep_t); the features show the frames
    t, t-1, t-2 after the push, ramped with r(ep_t + dt) (the env advances ep_t between the two);
  * the phase freezes at [pi, pi] after a step whose |command| < 0.01 (stage-1 v2+ variants, incl. v4a).
No noise (eval-mode observation)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from ..stage2.reference import RAMP_S
from .obs_layout import STAGE2, size


@dataclass
class RobotState:
    q: np.ndarray          # (29,) measured joint angles, STOCK_G1_JOINTS order
    qd: np.ndarray         # (29,) joint velocities
    linvel: np.ndarray     # (3,) pelvis linear velocity, pelvis frame
    gyro: np.ndarray       # (3,) pelvis angular velocity, pelvis frame
    gravity: np.ndarray    # (3,) gravity direction in the pelvis IMU frame (upright: [0, 0, -1])


@dataclass
class RefFrame:
    q: np.ndarray          # (29,) reference joint targets, STOCK order
    root_vel: np.ndarray   # (3,) root velocity in the root frame (vx, vy, vz)
    height: float          # root height relative to the first frame
    yaw_rate: float


def stand_frame(default_pose) -> RefFrame:
    return RefFrame(q=np.asarray(default_pose, float).copy(), root_vel=np.zeros(3), height=0.0, yaw_rate=0.0)


class PhaseClock:
    def __init__(self, dt: float = 0.02, gait_freq: float = 1.375, freeze_at_zero_cmd: bool = True):
        self.dt, self.gait_freq, self.freeze = dt, gait_freq, freeze_at_zero_cmd
        self.phase = np.array([0.0, np.pi])

    def obs(self):
        return np.concatenate([np.cos(self.phase), np.sin(self.phase)])

    def advance(self, command):
        p = self.phase + 2 * np.pi * self.dt * self.gait_freq
        self.phase = np.fmod(p + np.pi, 2 * np.pi) - np.pi
        if self.freeze and np.linalg.norm(command) < 0.01:
            self.phase = np.array([np.pi, np.pi])


class LiveObsBuilder:
    def __init__(self, default_pose, dt: float = 0.02, ramp_s: float = RAMP_S, gait_freq: float = 1.375):
        self.default = np.asarray(default_pose, float)
        self.dt, self.ramp_s = dt, ramp_s
        self.clock = PhaseClock(dt, gait_freq)
        self.hist = deque(maxlen=3)            # newest first after push
        self.prev = None                       # the frame before this tick's push (the env's t_now)
        self.ep_t = 0.0
        self.ref_q_now = self.default.copy()   # ramped reference at t_now (the env's q_ref: upper-body residual base)

    def _r(self, t):
        return float(np.clip(t / self.ramp_s, 0.0, 1.0))

    def push(self, frame: RefFrame):
        self.prev = self.hist[0] if self.hist else frame
        self.hist.appendleft(frame)

    def build(self, state: RobotState, last_leg_act, last_upper) -> np.ndarray:
        if not self.hist:
            raise RuntimeError("push a reference frame (or the stand frame) before build()")
        r0, r1 = self._r(self.ep_t), self._r(self.ep_t + self.dt)
        now = self.prev
        self.ref_q_now = self.default + r0 * (now.q - self.default)
        command = np.array([r0 * now.root_vel[0], r0 * now.root_vel[1], r0 * now.yaw_rate])
        frames = [self.hist[min(i, len(self.hist) - 1)] for i in range(3)]          # t, t-1, t-2 (clamped)
        cur = frames[0]
        ref = np.concatenate([np.concatenate([r1 * (f.q - self.default) for f in frames]), r1 * np.asarray(cur.root_vel),
                              [r1 * cur.height], [r1 * cur.yaw_rate], np.asarray(last_upper, float)])
        obs = np.concatenate([state.linvel, state.gyro, state.gravity, command, np.asarray(state.q) - self.default,
                              state.qd, np.asarray(last_leg_act, float), self.clock.obs(), ref]).astype(np.float64)
        assert obs.shape == (size(STAGE2),)
        self.clock.advance(command)
        self.ep_t += self.dt
        return obs
