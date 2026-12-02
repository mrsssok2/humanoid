"""CPU MuJoCo physics for Gazebo integration version A (flag rl_stage2_live). Runs the STOCK G1 with the training env's
own model (exported from G1TrackEnv by scripts/gen_live_sim_model.py, so the v4a edits such as wrist kp 20 come along)
and steps it exactly as the env does: ctrl = motor targets, then n_substeps mj_step. No rclpy, no jax.
Known gap: training ran on the MJX backend of the config; CPU MuJoCo is not bit-identical (gated parity test)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from humanoid_rl.runtime.frames import quat_from_mat

DOWN = np.array([0.0, 0.0, -1.0])


@dataclass
class SimState:
    q: np.ndarray
    qd: np.ndarray
    linvel: np.ndarray
    gyro: np.ndarray
    gravity: np.ndarray
    quat: np.ndarray
    pelvis_z: float
    t: float
    xy: np.ndarray | None = None


def actuator_kp(model, joint: str) -> float:
    jid = model.joint(joint).id
    for i in range(model.nu):
        if model.actuator_trnid[i, 0] == jid:
            return float(model.actuator_gainprm[i, 0])
    raise KeyError(joint)


class MujocoSim:
    def __init__(self, model, ctrl_dt: float = 0.02, keyframe: str = "knees_bent", imu_site: str = "imu_in_pelvis",
                 root_body: str = "pelvis"):
        n = ctrl_dt / model.opt.timestep
        if abs(n - round(n)) > 1e-6 or round(n) < 1:
            raise ValueError(f"ctrl_dt {ctrl_dt} is not a multiple of the timestep {model.opt.timestep}")
        nh = model.nq - 7
        if model.nu != nh or model.nv - 6 != nh:
            raise ValueError(f"expected one actuator per hinge joint: nu {model.nu}, hinge joints {nh}")
        for i in range(model.nu):
            j = model.actuator_trnid[i, 0]
            if model.jnt_qposadr[j] != 7 + i or model.actuator_biasprm[i, 1] != -model.actuator_gainprm[i, 0]:
                raise ValueError(f"actuator {i} is not a position actuator on qpos[{7 + i}]")
        self.model, self.data = model, mujoco.MjData(model)
        self.n_substeps, self.ctrl_dt = int(round(n)), ctrl_dt
        self._key = model.keyframe(keyframe).id
        self._site = model.site(imu_site).id
        self._root = model.body(root_body).id
        self._lin = self._sensor("local_linvel_pelvis")
        self._gyr = self._sensor("gyro_pelvis")
        self.reset()

    @classmethod
    def from_mjb(cls, path, **kw):
        return cls(mujoco.MjModel.from_binary_path(str(Path(path))), **kw)

    def _sensor(self, name):
        s = self.model.sensor(name).id
        a = self.model.sensor_adr[s]
        return slice(a, a + self.model.sensor_dim[s])

    def reset(self):
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._key)
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = self.data.qpos[7:]
        mujoco.mj_forward(self.model, self.data)

    def step(self, targets):
        u = np.asarray(targets, dtype=np.float64)
        if u.shape != (self.model.nu,) or not np.all(np.isfinite(u)):
            raise ValueError(f"bad targets: shape {u.shape}, finite {bool(np.all(np.isfinite(u)))}")
        self.data.ctrl[:] = u
        mujoco.mj_step(self.model, self.data, nstep=self.n_substeps)

    def state(self) -> SimState:
        d = self.data
        R = d.site_xmat[self._site].reshape(3, 3)
        return SimState(q=d.qpos[7:].copy(), qd=d.qvel[6:].copy(), linvel=d.sensordata[self._lin].copy(),
                        gyro=d.sensordata[self._gyr].copy(), gravity=R.T @ DOWN, quat=quat_from_mat(R),
                        pelvis_z=float(d.xpos[self._root][2]), t=float(d.time),
                        xy=d.qpos[:2].copy())


class SimDriver:
    """Free-running sim at the control rate with the latest command (version A live loop, INC-0067): no physics before
    the first accepted command (the G1 falls on a PD hold), then each tick() steps with the last command held."""

    def __init__(self, sim, names):
        self.sim = sim
        self.idx = {n: i for i, n in enumerate(names)}
        self.u = np.asarray(sim.data.ctrl, float).copy()
        self.started = False
        self.n_bad = 0

    def command(self, names, positions) -> bool:
        u = self.u.copy()
        for n, p in zip(names, positions):
            if n in self.idx:
                u[self.idx[n]] = p
        if not np.all(np.isfinite(u)):
            self.n_bad += 1
            return False
        self.u, self.started = u, True
        return True

    def tick(self) -> bool:
        if not self.started:
            return False
        self.sim.step(self.u)
        return True
