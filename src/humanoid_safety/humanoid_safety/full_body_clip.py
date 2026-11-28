"""Full-body clips (teach mode of the KINEMATIC full-body emulator): channels and the safety check (pure Python).

A full-body clip has the 19 upper-body joints, the 12 leg joints and 5 base channels: base_x, base_y (m, relative
to the clip start), base_z (m, absolute pelvis height), base_roll, base_yaw (rad, relative to the neutral).
check_full_body: upper body through SafetyFilter.check (limits, speed, self-collision); legs within the URDF limits
tightened by safety.yaml legs.joint_limit_overrides and under legs.velocity_caps; base within full_body ranges and
under its speed caps. Every number comes from safety.yaml.
"""
from __future__ import annotations

import numpy as np

from humanoid_common.clip import Clip
from humanoid_common.joints import LEG_JOINTS

from .trajectory_filter import UPPER_BODY_JOINTS, SafetyFilter, Verdict

BASE_CHANNELS = ("base_x", "base_y", "base_z", "base_roll", "base_yaw")
FULL_BODY_JOINTS = tuple(UPPER_BODY_JOINTS) + tuple(LEG_JOINTS) + BASE_CHANNELS
_SF = None


def _filter():
    global _SF
    if _SF is None:
        _SF = SafetyFilter()
    return _SF


def split(clip: Clip):
    """-> (upper Clip | None, legs Clip | None, base Clip | None)."""
    def part(names):
        names = [n for n in names if n in clip.joint_names]
        if not names:
            return None
        return Clip(names, clip.times, clip.positions[:, [clip.index(n) for n in names]], clip.meta)
    return part(UPPER_BODY_JOINTS), part(LEG_JOINTS), part(BASE_CHANNELS)


def _speed(c: Clip, j):
    return np.abs(np.diff(c.positions[:, j]) / np.diff(c.times)) if c.n_frames > 1 else np.zeros(1)


def check_full_body(clip: Clip, stand_z: float = 0.81, sf: SafetyFilter | None = None) -> Verdict:
    sf = sf or _filter()
    if not np.all(np.isfinite(clip.positions)):
        return Verdict(False, "invalid", "non-finite values")
    upper, legs, base = split(clip)
    if upper is not None:
        v = sf.check(upper)
        if not v.ok:
            return v
    cfg = sf.config
    if legs is not None:
        from humanoid_common.kinematics import URDFModel
        from humanoid_common.paths import G1PL_URDF
        from .leg_gate import leg_limits
        lim = leg_limits(cfg, URDFModel(G1PL_URDF))
        for j, n in enumerate(legs.joint_names):
            lo, hi = lim[n]
            q = legs.positions[:, j]
            if q.max() > hi + 1e-6:
                return Verdict(False, "joint_limit", f"{n} reaches {q.max():.2f} rad, above its limit {hi:.2f}")
            if q.min() < lo - 1e-6:
                return Verdict(False, "joint_limit", f"{n} reaches {q.min():.2f} rad, below its limit {lo:.2f}")
            cap = next(v for g, v in cfg.leg_velocity_caps.items() if g in n)
            s = _speed(legs, j).max()
            if s > cap + 1e-6:
                return Verdict(False, "speed", f"{n} moves at {s:.1f} rad/s, over its cap {cap:.1f}")
    if base is not None:
        fb = cfg.full_body
        b = {n: base.positions[:, base.joint_names.index(n)] for n in base.joint_names}
        if "base_z" in b:
            lo, hi = stand_z + fb["z_range_m"][0], stand_z + fb["z_range_m"][1]
            if b["base_z"].max() > hi + 1e-6 or b["base_z"].min() < lo - 1e-6:
                return Verdict(False, "base_range", f"base_z leaves {lo:.2f}..{hi:.2f} m")
        for n, key in (("base_roll", "max_roll_rad"), ("base_yaw", "max_yaw_rad")):
            if n in b and np.abs(b[n]).max() > fb[key] + 1e-6:
                return Verdict(False, "base_range", f"{n} reaches {np.abs(b[n]).max():.2f} rad, over {fb[key]:.2f}")
        dt = np.diff(base.times)
        if "base_x" in b and "base_y" in b and len(dt):
            v = np.hypot(np.diff(b["base_x"]), np.diff(b["base_y"])) / dt
            if v.max() > fb["max_speed_xy_m_s"] + 1e-6:
                return Verdict(False, "speed", f"base_x/base_y move at {v.max():.2f} m/s, over {fb['max_speed_xy_m_s']:.2f}")
        for n, key in (("base_z", "max_speed_z_m_s"), ("base_roll", "max_ang_speed_rad_s"), ("base_yaw", "max_ang_speed_rad_s")):
            if n in b and len(dt):
                v = np.abs(np.diff(b[n]) / dt).max()
                if v > fb[key] + 1e-6:
                    return Verdict(False, "speed", f"{n} moves at {v:.2f}/s, over {fb[key]:.2f}")
    return Verdict(True)
