"""Stage-2 root tracking (flag --root-track, default off): the reference root path in the world and the reward terms
that pull the robot's root onto it. xp = numpy or jax.numpy. The integration matches rl_eval_stage2.py's root-drift
check exactly (velocity rotated by the current reference heading, then the heading advanced)."""
from __future__ import annotations

STANDING_EPS = 0.05          # reference counts as standing below this root speed (m/s) and yaw rate (rad/s)


def integrate(xp, ref_xy, ref_yaw, v_body_xy, yaw_rate, dt):
    c, s = xp.cos(ref_yaw), xp.sin(ref_yaw)
    v = xp.stack([c * v_body_xy[0] - s * v_body_xy[1], s * v_body_xy[0] + c * v_body_xy[1]])
    return ref_xy + dt * v, ref_yaw + dt * yaw_rate


def wrap(xp, a):
    return xp.arctan2(xp.sin(a), xp.cos(a))


def terms(xp, xy, yaw, ref_xy, ref_yaw, base_v_xy, standing, sig_pos=0.3, sig_heading=0.3):
    e_pos = xp.sum(xp.square(xy - ref_xy))
    e_yaw = wrap(xp, yaw - ref_yaw)
    return {"track_root_pos": xp.exp(-e_pos / sig_pos ** 2),
            "track_root_heading": xp.exp(-xp.square(e_yaw) / sig_heading ** 2),
            "stand_drift": xp.where(standing, xp.sum(xp.square(base_v_xy)), 0.0),
            # linear errors (never saturate; --root-track-linear scales them negative)
            "root_pos_err": xp.sqrt(e_pos + 1e-12),          # eps: finite gradient at zero error
            "root_heading_err": xp.abs(e_yaw)}


def is_standing(xp, v_body_xy, yaw_rate):
    return (xp.sqrt(xp.sum(xp.square(v_body_xy))) < STANDING_EPS) & (xp.abs(yaw_rate) < STANDING_EPS)
