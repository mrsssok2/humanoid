"""Held-out tests (committed before the code): KINEMATIC leg stepping animation (flag walk_leg_animation).

An ANIMATION synced to the commanded base velocity, NOT walking: the base pose is set kinematically, the legs swing
in rhythm in the air; nothing balances or carries weight.
Spec:
  humanoid_common.joints.LEG_JOINTS = 12 names: for side in (left, right): hip_pitch, hip_roll, hip_yaw, knee,
    ankle_pitch, ankle_roll ("<side>_<name>_joint").
  humanoid_control.gait: load_gait_config(path=None) -> GaitConfig (src/humanoid_control/config/gait.yaml, fails
    closed); Gait(cfg).step(t, (vx, vy, wz)) -> {joint: rad} for LEG_JOINTS (body-frame velocity as published on
    /humanoid/base/cmd_vel: x forward, y left, wz CCW). cfg.v_ref = (vx, vy, wz) reference speeds (full stride).
    * speed 0 (after a smooth settle) -> exactly the stand pose (all 0), no oscillation;
    * left and right legs alternate (never both feet lifted), step frequency in [f_min_hz, f_max_hz], rising with
      speed; stride (foot travel) rising with speed;
    * direction (URDF FK, pelvis frame): the swinging foot travels WITH the commanded velocity (forward -> +x,
      backward -> -x, robot's left (vy > 0) -> +y, right -> -y), the stance foot against it. No mirror swap.
    * smooth: per 20 ms step every joint changes < 0.1 rad, even for a jump from 0 to 5 x v_ref; always inside the
      URDF limits.
"""
from __future__ import annotations

import numpy as np
import pytest

from humanoid_common.joints import LEG_JOINTS
from humanoid_common.kinematics import URDFModel
from humanoid_common.paths import G1PL_URDF
from humanoid_control.gait import Gait, GaitConfig, load_gait_config

DT = 0.02
MODEL = URDFModel(G1PL_URDF)
CHAINS = {s: MODEL.chain("pelvis", f"{s}_ankle_roll_link") for s in ("left", "right")}
LIMITS = MODEL.limits() if hasattr(MODEL, "limits") else None


def foot(q, side):
    ch = CHAINS[side]
    return ch.fk(np.array([q[n] for n in ch.joint_names])).joint_origin(f"{side}_ankle_roll_joint")


STAND = {s: foot(dict.fromkeys(LEG_JOINTS, 0.0), s) for s in ("left", "right")}


def run(g, v, secs, t0=0.0):
    out, t = [], t0
    for _ in range(int(round(secs / DT))):
        out.append((t, g.step(t, v)))
        t += DT
    return out, t


def feet(seq):
    return {s: np.array([foot(q, s) for _, q in seq]) for s in ("left", "right")}


def lifted(P, side):
    return P[side][:, 2] > STAND[side][2] + 0.01


def swing_stance_velocity(seq, axis):
    P = feet(seq)
    res = {}
    for s in ("left", "right"):
        v = np.gradient(P[s][:, axis], DT)
        up = lifted(P, s)
        down = P[s][:, 2] < STAND[s][2] + 0.002
        res[s] = (float(v[up].mean()), float(v[down].mean()))
    return res


@pytest.fixture()
def cfg():
    return load_gait_config()


def test_joint_names():
    assert len(LEG_JOINTS) == 12
    assert LEG_JOINTS[:6] == ("left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
                              "left_ankle_pitch_joint", "left_ankle_roll_joint")
    assert all(n in MODEL.joints for n in LEG_JOINTS)


def test_config(cfg):
    assert isinstance(cfg, GaitConfig)
    assert 0 < cfg.f_min_hz < cfg.f_max_hz < 3.0
    assert len(cfg.v_ref) == 3 and all(v > 0 for v in cfg.v_ref)


def test_zero_speed_is_stand_without_oscillation(cfg):
    g = Gait(cfg)
    seq, t = run(g, (0.0, 0.0, 0.0), 2.0)
    seq, _ = run(g, (0.0, 0.0, 0.0), 2.0, t)
    for _, q in seq:
        assert set(q) == set(LEG_JOINTS)
        assert all(abs(v) < 1e-6 for v in q.values())


@pytest.mark.parametrize("v,axis,sign", [((1, 0, 0), 0, +1), ((-1, 0, 0), 0, -1), ((0, 1, 0), 1, +1), ((0, -1, 0), 1, -1)])
def test_swing_foot_moves_with_the_command(cfg, v, axis, sign):
    g = Gait(cfg)
    vel = tuple(a * r for a, r in zip(v, cfg.v_ref))
    _, t = run(g, vel, 1.5)                    # spin up
    seq, _ = run(g, vel, 4.0, t)
    r = swing_stance_velocity(seq, axis)
    for side, (swing, stance) in r.items():
        assert sign * swing > 0.02, (side, r)              # swing foot goes WITH the robot's motion
        assert sign * stance < 0.0, (side, r)              # stance foot pushes the other way


def test_legs_alternate(cfg):
    g = Gait(cfg)
    _, t = run(g, (cfg.v_ref[0], 0, 0), 1.5)
    seq, _ = run(g, (cfg.v_ref[0], 0, 0), 4.0, t)
    P = feet(seq)
    L, R = lifted(P, "left"), lifted(P, "right")
    assert L.any() and R.any() and not (L & R).any()


def _onsets(seq):
    L = lifted(feet(seq), "left")
    return int(np.sum(L[1:] & ~L[:-1]))


def test_frequency_and_stride_scale_with_speed(cfg):
    res = {}
    for frac in (0.3, 1.0):
        g = Gait(cfg)
        _, t = run(g, (frac * cfg.v_ref[0], 0, 0), 2.0)
        seq, _ = run(g, (frac * cfg.v_ref[0], 0, 0), 6.0, t)
        res[frac] = (g.freq_hz, _onsets(seq), float(np.ptp(feet(seq)["left"][:, 0])))
    for f, n, _ in res.values():
        assert cfg.f_min_hz - 1e-9 <= f <= cfg.f_max_hz + 1e-9 and n >= 3
    assert res[1.0][0] > res[0.3][0] and res[1.0][1] >= res[0.3][1]
    assert res[1.0][2] > res[0.3][2] * 1.5


def test_turning_uses_hip_yaw(cfg):
    g = Gait(cfg)
    _, t = run(g, (0, 0, cfg.v_ref[2]), 1.5)
    seq, _ = run(g, (0, 0, cfg.v_ref[2]), 3.0, t)
    yaw = np.array([q["left_hip_yaw_joint"] for _, q in seq])
    assert np.ptp(yaw) > 0.05


def test_smooth_and_within_limits(cfg):
    g = Gait(cfg)
    seq, t = run(g, (0, 0, 0), 1.0)
    s2, t = run(g, tuple(5 * r for r in cfg.v_ref), 4.0, t)
    s3, _ = run(g, (0, 0, 0), 3.0, t)
    seq = seq + s2 + s3
    lim = {n: (j.lower, j.upper) for n, j in MODEL.joints.items() if n in LEG_JOINTS}
    for (_, a), (_, b) in zip(seq, seq[1:]):
        for n in LEG_JOINTS:
            assert abs(b[n] - a[n]) < 0.1, n
            assert lim[n][0] - 1e-9 <= b[n] <= lim[n][1] + 1e-9, (n, b[n])
    assert all(abs(v) < 0.01 for v in s3[-1][1].values())         # back to stand within 3 s


def test_bad_config_rejected(tmp_path):
    import yaml
    from humanoid_control.gait import DEFAULT_GAIT_CONFIG
    d = yaml.safe_load(open(DEFAULT_GAIT_CONFIG))
    d["f_min_hz"] = d["f_max_hz"] + 1
    p = tmp_path / "g.yaml"
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(ValueError):
        load_gait_config(p)
